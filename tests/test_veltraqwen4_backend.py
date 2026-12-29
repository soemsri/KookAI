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
        self.assertEqual(model["description"], veltraqwen4_backend.DESCRIPTION_HARNESS)
        self.assertFalse(model["capabilities"]["thinking"])
        self.assertTrue(model["capabilities"]["vision"])
        self.assertEqual(model["capabilities"]["effort"], [])
        self.assertEqual(model["capabilities"]["speed"], [])

    def test_discover_models_respects_direct_harness_and_vision_off_overrides(self):
        payload = {"data": [{"id": "Qwen/Qwen4-35B-A3B", "owned_by": "veltra"}]}
        with mock.patch.dict(
            os.environ,
            {"KOOKAI_VELTRAQWEN4_HARNESS": "none", "KOOKAI_VELTRAQWEN4_VISION": "0"},
        ), mock.patch.object(local_backend, "_request", return_value=iter([payload])):
            models = veltraqwen4_backend.discover_models(force=True)
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["description"], veltraqwen4_backend.DESCRIPTION_DIRECT)
        self.assertFalse(models[0]["capabilities"]["vision"])

    def test_dsh_env_applies_veltra_defaults_and_overrides(self):
        default_env = veltraqwen4_backend.dsh_env({})
        self.assertEqual(default_env["KOOKAI_DSH_DEFAULT_MAX_TOKENS"], "6144")
        env = veltraqwen4_backend.dsh_env(
            {
                "KOOKAI_DSH_CONTEXT_WINDOW": "131072",
                "KOOKAI_VELTRAQWEN4_DSH_DEFAULT_MAX_TOKENS": "4096",
            }
        )
        self.assertEqual(env["KOOKAI_DSH_CONTEXT_WINDOW"], "32768")
        self.assertEqual(env["KOOKAI_DSH_DEFAULT_MAX_TOKENS"], "4096")
        self.assertEqual(env["KOOKAI_DSH_MAX_REQUEST_IMAGES"], "8")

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

    def test_run_local_llm_routes_veltraqwen4_through_dsh_by_default(self):
        catalog = {
            "schema_version": 1,
            "catalog_version": "test-veltraqwen4",
            "default_model": VELTRA_LOCAL_MODEL["id"],
            "models": [VELTRA_LOCAL_MODEL],
        }
        with mock.patch.object(main, "load_runtime_model_catalog", return_value=catalog), \
             mock.patch.object(main, "should_use_claude_local_harness", return_value=False), \
             mock.patch.object(main, "should_use_dsh_harness", return_value=True), \
             mock.patch.object(main, "run_dsh_local_cli", return_value=("wrote file", "local_dsh_v1")) as run_dsh, \
             mock.patch.object(main, "complete_local") as complete:
            reply, cid = main.run_local_llm(
                "hi", VELTRA_LOCAL_MODEL["id"], "conv_veltraqwen4_test", "agy"
            )
        self.assertEqual(reply, "wrote file")
        self.assertEqual(cid, "local_dsh_v1")
        run_dsh.assert_called_once()
        complete.assert_not_called()

    def test_run_local_llm_direct_chat_fallback_when_veltra_harness_none(self):
        catalog = {
            "schema_version": 1,
            "catalog_version": "test-veltraqwen4",
            "default_model": VELTRA_LOCAL_MODEL["id"],
            "models": [VELTRA_LOCAL_MODEL],
        }
        with mock.patch.dict(os.environ, {"KOOKAI_VELTRAQWEN4_HARNESS": "none"}), \
             mock.patch.object(main, "load_runtime_model_catalog", return_value=catalog), \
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

    def test_run_local_llm_trims_long_history_and_drops_failed_or_cancelled_turns(self):
        catalog = {
            "schema_version": 1,
            "catalog_version": "test-veltraqwen4",
            "default_model": VELTRA_LOCAL_MODEL["id"],
            "models": [VELTRA_LOCAL_MODEL],
        }
        prior = []
        for idx in range(16):
            prior.append({"role": "user", "content": f"old-q-{idx} " + ("ก" * 1500)})
            prior.append({"role": "assistant", "content": f"old-a-{idx} " + ("ข" * 1500)})
        prior.extend(
            [
                {"role": "user", "content": "recent valid question"},
                {
                    "role": "assistant",
                    "content": (
                        "⚠️ *[Automatic Failover: Provider **agy** encountered an error or was unavailable. "
                        "Successfully failed over to **codex** (GPT-5.4)]*\n\n"
                        "recent valid answer"
                    ),
                },
                {"role": "user", "content": "failed failover prompt"},
                {
                    "role": "assistant",
                    "content": (
                        "⚠️ *[Automatic Failover: Provider **agy** encountered an error or was unavailable. "
                        "Successfully failed over to **muse** (Muse Spark 1.2)]*\n\n"
                        "[Meta API Error 402]: Billing verification failed."
                    ),
                },
                {"role": "user", "content": "cancelled prompt"},
                {"role": "assistant", "content": "⏹️ **Prompt cancelled by user**"},
                {"role": "user", "content": "Hi"},
                {
                    "role": "assistant",
                    "content": "❌ **Execution Error**: Local LLM returned HTTP 400; check the model is running",
                },
            ]
        )
        original_len = len(prior)
        chats = {"conv_long_veltra": list(prior)}
        with mock.patch.dict(os.environ, {"KOOKAI_VELTRAQWEN4_HARNESS": "none"}), \
             mock.patch.object(main, "load_runtime_model_catalog", return_value=catalog), \
             mock.patch.object(main, "in_memory_chats", chats), \
             mock.patch.object(main, "complete_local", return_value="สวัสดีครับ") as complete:
            reply, cid = main.run_local_llm(
                "Hi", VELTRA_LOCAL_MODEL["id"], "conv_long_veltra", "KookAI"
            )
        self.assertEqual(reply, "สวัสดีครับ")
        self.assertEqual(cid, "conv_long_veltra")
        # Canonical/in-memory transcript must not be destructively truncated by run_local_llm.
        self.assertEqual(len(chats["conv_long_veltra"]), original_len)
        sent_messages = complete.call_args.args[1]
        self.assertEqual(sent_messages[0]["role"], "system")
        non_system = sent_messages[1:]
        self.assertEqual(non_system[-1], {"role": "user", "content": "Hi"})
        # Strict user/assistant alternation starting with user.
        expected_roles = ["user" if i % 2 == 0 else "assistant" for i in range(len(non_system))]
        self.assertEqual([m["role"] for m in non_system], expected_roles)
        history_chars = sum(len(m["content"]) for m in non_system[:-1])
        self.assertLessEqual(history_chars, main.DEFAULT_VELTRAQWEN4_HISTORY_CHARS)
        joined = "\n".join(m["content"] for m in non_system[:-1])
        self.assertIn("recent valid question", joined)
        self.assertIn("recent valid answer", joined)
        self.assertNotIn("Automatic Failover", joined)
        self.assertNotIn("Meta API Error", joined)
        self.assertNotIn("Prompt cancelled by user", joined)
        self.assertNotIn("Execution Error", joined)

    def test_veltra_history_stride_preserves_prefix_across_consecutive_turns(self):
        def make_pairs(count: int) -> list[dict]:
            items: list[dict] = []
            for idx in range(count):
                items.append({"role": "user", "content": f"u-{idx}-" + ("a" * 600)})
                items.append({"role": "assistant", "content": f"a-{idx}-" + ("b" * 600)})
            return items

        # Each pair is ~1,208 chars, so at most 9 pairs fit in 12,000 chars.
        # Stride=3 keeps the oldest retained turn anchored across 3 consecutive turns:
        # counts 10, 11, 12 -> min_start 1, 2, 3 -> all anchor at u-3;
        # counts 13, 14, 15 -> min_start 4, 5, 6 -> all anchor at u-6.
        starts_bucket_1 = [
            main._select_local_direct_history_messages(make_pairs(n), max_chars=12000)[0]["content"][:6]
            for n in (10, 11, 12)
        ]
        starts_bucket_2 = [
            main._select_local_direct_history_messages(make_pairs(n), max_chars=12000)[0]["content"][:6]
            for n in (13, 14, 15)
        ]
        self.assertEqual(starts_bucket_1, ["u-3-aa", "u-3-aa", "u-3-aa"])
        self.assertEqual(starts_bucket_2, ["u-6-aa", "u-6-aa", "u-6-aa"])



class VeltraQwen4CatalogAndConnectTests(unittest.TestCase):
    def setUp(self):
        local_backend._cache.clear()
        self._env = mock.patch.dict(
            os.environ,
            {
                "KOOKAI_DGX1214_ENABLED": "0",
                "KOOKAI_VELTRAQWEN4_ENABLED": "0",
            },
        )
        self._env.start()
        self.addCleanup(self._env.stop)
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


class VeltraQwen4DshMaxTokensRecoveryTests(unittest.TestCase):
    def setUp(self):
        local_backend._cache.clear()
        self._env = mock.patch.dict(
            os.environ,
            {
                "KOOKAI_LOCAL_HARNESS": "dsh",
                "KOOKAI_VELTRAQWEN4_ENABLED": "1",
                "KOOKAI_VELTRAQWEN4_URL": "http://127.0.0.1:8099/v1",
                "KOOKAI_VELTRAQWEN4_API_KEY": "",
            },
        )
        self._env.start()
        self.addCleanup(self._env.stop)
        self.addCleanup(local_backend._cache.clear)
        self.catalog = {
            "schema_version": 1,
            "catalog_version": "test-veltraqwen4-dsh",
            "default_model": VELTRA_LOCAL_MODEL["id"],
            "models": [VELTRA_LOCAL_MODEL],
        }

    def test_veltra_dsh_env_overrides_256k_ambient_compaction_and_pruner_settings(self):
        merged = veltraqwen4_backend.dsh_env(
            {
                "KOOKAI_DSH_CONTEXT_WINDOW": "262144",
                "KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO": "0.78",
                "KOOKAI_DSH_TOOL_PRUNE_THRESHOLD_CHARS": "49152",
            }
        )
        self.assertEqual(merged["KOOKAI_DSH_CONTEXT_WINDOW"], "32768")
        self.assertEqual(merged["KOOKAI_DSH_DEFAULT_MAX_TOKENS"], "6144")
        self.assertEqual(merged["KOOKAI_DSH_LITE_HARNESS"], "1")
        self.assertEqual(merged["KOOKAI_DSH_COMPACTION_HEADROOM_TOKENS"], "4096")
        self.assertEqual(merged["KOOKAI_DSH_TOOL_PRUNE_THRESHOLD_CHARS"], "8192")
        self.assertEqual(merged["KOOKAI_DSH_SPILL_MAX_INLINE_TOKENS"], "4096")

    def test_resumed_dsh_session_hitting_max_tokens_recovers_with_clean_fresh_session(self):
        import json as _json
        import subprocess as _sp

        calls = []
        loop_text = "The user greeted me.\n\n" + "\n\n".join(
            ["I'll respond with a friendly greeting and ask what they'd like to work on."] * 20
        )

        def fake_run_agent(cmd, cwd_path, **kwargs):
            calls.append((list(cmd), kwargs.get("stdin_text", "")))
            if "--session-id" in cmd:
                sid = cmd[cmd.index("--session-id") + 1]
                out = "\n".join(
                    [
                        _json.dumps({"type": "session", "sessionId": sid}),
                        _json.dumps({"type": "final", "sessionId": sid, "reason": {"kind": "max-tokens"}, "text": loop_text}),
                    ]
                )
                return _sp.CompletedProcess(cmd, 1, stdout=out, stderr="")
            out = "\n".join(
                [
                    _json.dumps({"type": "session", "sessionId": "session-clean-2"}),
                    _json.dumps({"type": "final", "sessionId": "session-clean-2", "reason": {"kind": "completed"}, "text": "สวัสดีครับ! มีอะไรให้ช่วยไหมครับ"}),
                ]
            )
            return _sp.CompletedProcess(cmd, 0, stdout=out, stderr="")

        prior_history = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hi! How can I help you today?"},
            {"role": "user", "content": "สวัสดี"},
            {
                "role": "assistant",
                "content": "⚠️ **DeepSeek Harness CLI Error (Exit Code 1)**\n\n```\nmax-tokens\n```",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = os.path.join(tmp, "KookAI")
            os.makedirs(ws_dir)
            with (
                mock.patch.object(main, "PROJECTS_ROOTS", (tmp,)),
                mock.patch.object(main, "load_runtime_model_catalog", return_value=self.catalog),
                mock.patch.object(main, "should_use_claude_local_harness", return_value=False),
                mock.patch.object(main, "should_use_dsh_harness", return_value=True),
                mock.patch.object(main, "resolve_dsh_executable", return_value="dsh"),
                mock.patch.object(main, "convo_id_mapping", {}),
                mock.patch.object(main, "in_memory_chats", {"local_dsh_poisoned-1": list(prior_history)}),
                mock.patch.object(main, "run_agent_command", side_effect=fake_run_agent),
            ):
                reply, cid = main.run_local_llm(
                    "สวัสดี",
                    VELTRA_LOCAL_MODEL["id"],
                    "local_dsh_poisoned-1",
                    "KookAI",
                    target="Real",
                )
        self.assertEqual(reply, "สวัสดีครับ! มีอะไรให้ช่วยไหมครับ")
        self.assertEqual(cid, "local_dsh_session-clean-2")
        self.assertEqual(len(calls), 2)
        self.assertIn("--session-id", calls[0][0])
        self.assertNotIn("--session-id", calls[1][0])
        # Clean prior turn is retained, while the failed max-tokens turn pair is stripped.
        self.assertIn("[User]: Hi", calls[1][1])
        self.assertIn("[Assistant]: Hi! How can I help you today?", calls[1][1])
        self.assertNotIn("DeepSeek Harness CLI Error", calls[1][1])

    def test_fresh_dsh_degenerate_max_tokens_falls_back_to_direct_veltra_without_cloud_or_dup_history(self):
        import json as _json
        import subprocess as _sp

        loop_text = "\n\n".join(
            ["I'll respond with a friendly greeting and ask what they'd like to work on. I'll keep it simple."] * 20
        )

        def always_loop_dsh(cmd, cwd_path, **kwargs):
            out = "\n".join(
                [
                    _json.dumps({"type": "session", "sessionId": "session-loop"}),
                    _json.dumps({"type": "final", "sessionId": "session-loop", "reason": {"kind": "max-tokens"}, "text": loop_text}),
                ]
            )
            return _sp.CompletedProcess(cmd, 1, stdout=out, stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = os.path.join(tmp, "KookAI")
            os.makedirs(ws_dir)
            chats = {
                "local_dsh_old-loop": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ]
            }
            mapping = {}
            with (
                mock.patch.object(main, "PROJECTS_ROOTS", (tmp,)),
                mock.patch.object(main, "CANONICAL_CONVERSATIONS_FILE", os.path.join(tmp, "conversations.json")),
                mock.patch.object(main, "CONVERSATION_METADATA_FILE", os.path.join(tmp, "metadata.json")),
                mock.patch.object(main, "get_workspace_alignment_context", return_value=""),
                mock.patch.object(main, "load_runtime_model_catalog", return_value=self.catalog),
                mock.patch.object(main, "should_use_claude_local_harness", return_value=False),
                mock.patch.object(main, "should_use_dsh_harness", return_value=True),
                mock.patch.object(main, "resolve_dsh_executable", return_value="dsh"),
                mock.patch.object(main, "convo_id_mapping", mapping),
                mock.patch.object(main, "in_memory_chats", chats),
                mock.patch.object(main, "run_agent_command", side_effect=always_loop_dsh),
                mock.patch.object(main, "complete_local", return_value="สวัสดีครับจาก Veltra โดยตรง!") as direct_complete,
                mock.patch.object(main, "is_provider_available") as cloud_available,
            ):
                req = main.ChatRequest(
                    message="สวัสดี",
                    model=VELTRA_LOCAL_MODEL["id"],
                    provider="local",
                    workspace="KookAI",
                    target="Real",
                    conversation_id="local_dsh_old-loop",
                )
                res = main.build_chat_response(req)
                saved_cid = res["conversation_id"]
                self.assertEqual(res["reply"], "สวัสดีครับจาก Veltra โดยตรง!")
                self.assertFalse(saved_cid.startswith("local_dsh_"))
                cloud_available.assert_not_called()
                direct_complete.assert_called_once()
                sent_msgs = direct_complete.call_args.args[1]
                self.assertEqual(
                    [m["role"] for m in sent_msgs],
                    ["system", "user", "assistant", "user"],
                )
                # Ensure rotated in-memory transcript has exact 4 messages (no doubled prior history).
                self.assertEqual(len(chats[saved_cid]), 4)

    def test_fresh_dsh_non_repetitive_max_tokens_salvages_partial_answer(self):
        import json as _json
        import subprocess as _sp

        genuine_partial = "\n".join(
            f"Step {i}: Detailed architectural analysis of subsystem {i} and its failover invariants."
            for i in range(1, 20)
        )

        def truncated_dsh(cmd, cwd_path, **kwargs):
            out = "\n".join(
                [
                    _json.dumps({"type": "session", "sessionId": "session-trunc"}),
                    _json.dumps({"type": "final", "sessionId": "session-trunc", "reason": {"kind": "max-tokens"}, "text": genuine_partial}),
                ]
            )
            return _sp.CompletedProcess(cmd, 1, stdout=out, stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = os.path.join(tmp, "KookAI")
            os.makedirs(ws_dir)
            with (
                mock.patch.object(main, "PROJECTS_ROOTS", (tmp,)),
                mock.patch.object(main, "load_runtime_model_catalog", return_value=self.catalog),
                mock.patch.object(main, "should_use_claude_local_harness", return_value=False),
                mock.patch.object(main, "should_use_dsh_harness", return_value=True),
                mock.patch.object(main, "resolve_dsh_executable", return_value="dsh"),
                mock.patch.object(main, "convo_id_mapping", {}),
                mock.patch.object(main, "in_memory_chats", {}),
                mock.patch.object(main, "run_agent_command", side_effect=truncated_dsh),
                mock.patch.object(main, "complete_local") as direct_complete,
            ):
                reply, cid = main.run_local_llm(
                    "Explain all subsystems",
                    VELTRA_LOCAL_MODEL["id"],
                    "conv_fresh_1",
                    "KookAI",
                )
        self.assertIn("Step 1: Detailed architectural analysis", reply)
        self.assertIn("per-turn token limit", reply)
        self.assertEqual(cid, "conv_fresh_1")
        direct_complete.assert_not_called()


if __name__ == "__main__":
    unittest.main()
