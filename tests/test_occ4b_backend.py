"""Tests for the optional OCC-4B local llama.cpp endpoint (`occ4b_backend`).

All external I/O is mocked: no live llama-server or network call is required.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from fastapi.testclient import TestClient

import dsh_backend
import local_backend
import main
import occ4b_backend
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

OCC4B_LOCAL_MODEL = {
    "id": "local-occ4b-test",
    "label": "occ-ai/OCC-4B (Local)",
    "description": occ4b_backend.DESCRIPTION,
    "provider": "local",
    "cli_model": "local/occ-ai/OCC-4B",
    "badge": "Local",
    "usage_bucket": "local",
    "enabled": True,
    "local_endpoint": occ4b_backend.LOCAL_ENDPOINT_ID,
    "capabilities": {
        "effort": [], "speed": [], "thinking": True,
        "thinking_required": False, "vision": True,
    },
}


class Occ4bBackendTests(unittest.TestCase):
    def setUp(self):
        local_backend._cache.clear()
        self._env = mock.patch.dict(
            os.environ,
            {
                "KOOKAI_OCC4B_ENABLED": "1",
                "KOOKAI_OCC4B_URL": "http://127.0.0.1:8098/v1",
                "KOOKAI_OCC4B_API_KEY": "",
            },
        )
        self._env.start()
        self.addCleanup(self._env.stop)
        self.addCleanup(local_backend._cache.clear)

    def test_disabled_endpoint_yields_no_models(self):
        with mock.patch.dict(os.environ, {"KOOKAI_OCC4B_ENABLED": "0"}), \
             mock.patch.object(local_backend, "_request") as request:
            self.assertEqual(occ4b_backend.discover_models(force=True), [])
        request.assert_not_called()

    def test_discover_models_maps_local_endpoint_and_capabilities(self):
        payload = {"data": [{"id": "occ-ai/OCC-4B", "owned_by": "llamacpp"}]}
        props = {"modalities": {"vision": True}}

        def fake_req(path, **kwargs):
            if path == "models":
                return iter([payload])
            if path == "/props":
                return iter([props])
            raise AssertionError(f"Unexpected path: {path}")

        with mock.patch.object(local_backend, "_request", side_effect=fake_req):
            models = occ4b_backend.discover_models(force=True)
        self.assertEqual(len(models), 1)
        model = models[0]
        self.assertEqual(model["provider"], "local")
        self.assertEqual(model["local_endpoint"], "occ4b")
        self.assertEqual(model["cli_model"], "local/occ-ai/OCC-4B")
        self.assertEqual(model["label"], "occ-ai/OCC-4B (Local)")
        self.assertEqual(model["description"], occ4b_backend.DESCRIPTION_HARNESS)
        self.assertTrue(model["capabilities"]["thinking"])
        self.assertFalse(model["capabilities"]["thinking_required"])
        self.assertTrue(model["capabilities"]["vision"])
        self.assertEqual(model["capabilities"]["effort"], [])
        self.assertEqual(model["capabilities"]["speed"], [])

    def test_discover_models_respects_direct_harness_and_capability_overrides(self):
        payload = {"data": [{"id": "occ-ai/OCC-4B", "owned_by": "user"}]}
        with mock.patch.dict(
            os.environ,
            {
                "KOOKAI_OCC4B_HARNESS": "none",
                "KOOKAI_OCC4B_VISION": "0",
                "KOOKAI_OCC4B_THINKING": "0",
            },
        ), mock.patch.object(local_backend, "_request", return_value=iter([payload])):
            models = occ4b_backend.discover_models(force=True)
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["description"], occ4b_backend.DESCRIPTION_DIRECT)
        self.assertFalse(models[0]["capabilities"]["vision"])
        self.assertFalse(models[0]["capabilities"]["thinking"])

    def test_dsh_env_applies_occ4b_chat_template_enable_thinking_and_262k_override(self):
        default_env = occ4b_backend.dsh_env({})
        self.assertEqual(default_env["KOOKAI_DSH_CONTEXT_WINDOW"], "65536")
        self.assertEqual(default_env["KOOKAI_DSH_DEFAULT_MAX_TOKENS"], "8192")
        self.assertEqual(default_env["KOOKAI_DSH_THINKING_FORMAT"], "chat-template")
        self.assertEqual(
            default_env["KOOKAI_DSH_CHAT_TEMPLATE_THINKING_KEY"], "enable_thinking"
        )
        self.assertEqual(default_env["KOOKAI_DSH_LITE_HARNESS"], "1")

        # Verify dsh_backend patch document wires chatTemplateKwargs.enable_thinking
        patch_doc = dsh_backend.build_dsh_patch_document(
            "http://127.0.0.1:8098/v1",
            "occ-ai/OCC-4B",
            thinking=True,
            vision=True,
            env=default_env,
        )
        provider_entry = next(e for e in patch_doc if e["id"] == "llm-pi-ai")
        p_cfg = provider_entry["config"]["providers"][dsh_backend.DSH_LOCAL_PROVIDER_ID]
        self.assertEqual(p_cfg["compat"]["thinkingFormat"], "chat-template")
        self.assertIn("enable_thinking", p_cfg["compat"]["chatTemplateKwargs"])

        # Verify 262K native context override works cleanly
        overridden = occ4b_backend.dsh_env(
            {
                "KOOKAI_DSH_CONTEXT_WINDOW": "32768",
                "KOOKAI_OCC4B_DSH_CONTEXT_WINDOW": "262144",
            }
        )
        self.assertEqual(overridden["KOOKAI_DSH_CONTEXT_WINDOW"], "262144")

    def test_offline_and_invalid_url_handled_gracefully(self):
        with mock.patch.object(local_backend, "_request", side_effect=OSError("offline")):
            self.assertEqual(occ4b_backend.discover_models(force=True), [])
        with mock.patch.dict(os.environ, {"KOOKAI_OCC4B_URL": "file:///bad"}):
            with self.assertRaises(ValueError):
                occ4b_backend.base_url()
            self.assertEqual(occ4b_backend.discover_models(force=True), [])

    def test_env_keys_are_hot_reloadable(self):
        self.assertTrue(main._is_local_env_reload_key("KOOKAI_OCC4B_ENABLED"))
        self.assertTrue(main._is_local_env_reload_key("KOOKAI_OCC4B_URL"))
        self.assertTrue(main._is_local_env_reload_key("KOOKAI_OCC4B_DSH_CONTEXT_WINDOW"))


class Occ4bRoutingAndChatTests(unittest.TestCase):
    def setUp(self):
        local_backend._cache.clear()
        self._env = mock.patch.dict(
            os.environ,
            {
                "KOOKAI_OCC4B_ENABLED": "1",
                "KOOKAI_OCC4B_URL": "http://127.0.0.1:8098",
                "KOOKAI_OCC4B_API_KEY": "",
            },
        )
        self._env.start()
        self.addCleanup(self._env.stop)
        self.addCleanup(local_backend._cache.clear)

    def test_resolve_local_connection_returns_occ4b_url(self):
        url, key = main.resolve_local_connection(OCC4B_LOCAL_MODEL)
        self.assertEqual(url, "http://127.0.0.1:8098/v1")
        self.assertEqual(key, "")

    def test_resolve_local_connection_rejects_invalid_occ4b_url(self):
        with mock.patch.dict(os.environ, {"KOOKAI_OCC4B_URL": "file:///bad"}):
            with self.assertRaises(RuntimeError) as ctx:
                main.resolve_local_connection(OCC4B_LOCAL_MODEL)
        self.assertIn("KOOKAI_OCC4B_URL", str(ctx.exception))

    def test_run_local_llm_routes_occ4b_through_dsh_by_default(self):
        catalog = {
            "schema_version": 1,
            "catalog_version": "test-occ4b",
            "default_model": OCC4B_LOCAL_MODEL["id"],
            "models": [OCC4B_LOCAL_MODEL],
        }
        with mock.patch.object(main, "load_runtime_model_catalog", return_value=catalog), \
             mock.patch.object(main, "should_use_claude_local_harness", return_value=False), \
             mock.patch.object(main, "should_use_dsh_harness", return_value=True), \
             mock.patch.object(main, "run_dsh_local_cli", return_value=("searched docs", "local_dsh_occ1")) as run_dsh, \
             mock.patch.object(main, "complete_local") as complete:
            reply, cid = main.run_local_llm(
                "search workspace", OCC4B_LOCAL_MODEL["id"], "conv_occ4b_test", "KookAI", thinking=True
            )
        self.assertEqual(reply, "searched docs")
        self.assertEqual(cid, "local_dsh_occ1")
        run_dsh.assert_called_once()
        complete.assert_not_called()

    def test_complete_local_sends_chat_template_kwargs_enable_thinking_for_occ4b(self):
        captured = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                captured.append(json.loads(self.rfile.read(length)))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(
                    b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                )

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            for flag in (False, True):
                reply = local_backend.complete_local(
                    OCC4B_LOCAL_MODEL,
                    [{"role": "user", "content": "test"}],
                    thinking=flag,
                    base_url=base,
                    api_key="",
                )
                self.assertEqual(reply, "ok")
            self.assertEqual(captured[0]["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(captured[0]["max_tokens"], 4096)
            self.assertEqual(captured[1]["chat_template_kwargs"], {"enable_thinking": True})
            self.assertEqual(captured[1]["max_tokens"], 16384)

            # Non-occ4b models must NOT get unexpected chat_template_kwargs
            local_backend.complete_local(
                PRIMARY_LOCAL_MODEL,
                [{"role": "user", "content": "test"}],
                thinking=True,
                base_url=base,
                api_key="",
            )
            self.assertNotIn("chat_template_kwargs", captured[2])
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

    def test_runtime_catalog_and_connect_aggregate_occ4b(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        catalog_path = os.path.join(tmp.name, "model_catalog.json")
        base_catalog = load_model_catalog(main.BUILTIN_MODEL_CATALOG_PATH)
        save_model_catalog(catalog_path, base_catalog)
        client = TestClient(main.app)

        with mock.patch.object(main, "verify_authorization", return_value=True), \
             mock.patch.object(main, "can_manage_cli_connections", return_value=True), \
             mock.patch.object(main, "MODEL_CATALOG_PATH", new=catalog_path), \
             mock.patch.object(main, "reload_local_env_if_changed", return_value=False), \
             mock.patch.object(main, "model_catalog_sync_task", return_value=None), \
             mock.patch.object(main, "discover_local_models", return_value=[PRIMARY_LOCAL_MODEL]), \
             mock.patch.object(main, "discover_dgx1214_models", return_value=[]), \
             mock.patch.object(main, "discover_veltraqwen4_models", return_value=[]), \
             mock.patch.object(main, "discover_occ4b_models", return_value=[OCC4B_LOCAL_MODEL]):
            resp = client.get("/api/models?include_local=true")
            self.assertEqual(resp.status_code, 200)
            local_ids = [m["id"] for m in resp.json()["models"] if m["provider"] == "local"]
            self.assertEqual(local_ids, ["local-primary", "local-occ4b-test"])

            conn = client.post("/api/local/connect")
            self.assertEqual(conn.status_code, 200)
            self.assertIn("local-occ4b-test", [m["id"] for m in conn.json()["models"]])

    def test_port_bindable_preflight_detects_occupied_port(self):
        import socket as _socket

        holder = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
        if hasattr(_socket, "SO_EXCLUSIVEADDRUSE"):
            holder.setsockopt(_socket.SOL_SOCKET, _socket.SO_EXCLUSIVEADDRUSE, 1)
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        port = holder.getsockname()[1]
        try:
            self.assertFalse(main._is_tcp_port_bindable("127.0.0.1", port))
        finally:
            holder.close()
        self.assertTrue(main._is_tcp_port_bindable("127.0.0.1", port))


if __name__ == "__main__":
    unittest.main()
