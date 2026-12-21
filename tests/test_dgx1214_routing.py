"""Catalog / connect / routing tests for the DGX 1214 local endpoint.

Everything external is mocked here: no SSH tunnel is opened, no network call is
made, and no real ``dsh`` / Qwen / Claude CLI process is invoked. ``dsh_env``
from ``dgx1214_backend`` is exercised for real so the generated DeepSeek Harness
profile is checked against the verified cluster values.
"""
import contextlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

import dsh_backend
import main
from model_catalog import load_model_catalog, save_model_catalog


DGX_TUNNEL_URL = "http://127.0.0.1:19999/v1"
DGX_API_KEY = "sk-tf-dgx-1214-unit-test-key"
DGX_ENDPOINT = "dgx1214"

PRIMARY_LOCAL_MODEL = {
    "id": "local-primary",
    "label": "Qwen4-35B-A3B (Local)",
    "description": "Local LLM • DeepSeek Harness • workspace tools",
    "provider": "local",
    "cli_model": "local/Qwen4-35B-A3B",
    "badge": "Local",
    "usage_bucket": "local",
    "enabled": True,
    "local_endpoint": "primary",
    "capabilities": {
        "effort": [],
        "speed": [],
        "thinking": True,
        "thinking_required": False,
        "vision": False,
    },
}

DGX_LOCAL_MODEL = {
    "id": "local-dgx",
    "label": "DeepSeek-V4.1-Flash-1214 (Local)",
    "description": "Local LLM • DeepSeek Harness • workspace tools",
    "provider": "local",
    "cli_model": "local/DeepSeek-V4.1-Flash-1214",
    "badge": "Local",
    "usage_bucket": "local",
    "enabled": True,
    "local_endpoint": DGX_ENDPOINT,
    "capabilities": {
        "effort": [],
        "speed": [],
        "thinking": True,
        "thinking_required": False,
        "vision": True,
    },
}

_LOCAL_ENV_PREFIXES = ("KOOKAI_DSH_", "KOOKAI_DGX1214_", "KOOKAI_LOCAL_LLM_")
_LOCAL_ENV_EXACT = {
    "KOOKAI_LOCAL_HARNESS",
    "KOOKAI_LOCAL_VISION",
    "KOOKAI_LOCAL_THINKING",
}
# Primary endpoint tuning that must never leak into the DGX profile.
PRIMARY_DSH_AMBIENT = {
    "KOOKAI_LOCAL_LLM_URL": "http://127.0.0.1:1234/v1",
    "KOOKAI_LOCAL_LLM_API_KEY": "local",
    "KOOKAI_DSH_THINKING_FORMAT": "openai",
    "KOOKAI_DSH_CONTEXT_WINDOW": "262144",
    "KOOKAI_DSH_DEFAULT_MAX_TOKENS": "16384",
    "KOOKAI_DSH_TIMEOUT_MS": "1800000",
    "KOOKAI_DSH_STREAM_IDLE_TIMEOUT_MS": "900000",
    "KOOKAI_DSH_CACHE_RETENTION": "short",
    "KOOKAI_DSH_RETRY_MAX_RETRIES": "4",
    "KOOKAI_DSH_MAX_REQUEST_IMAGE_BYTES": "1048576",
    "KOOKAI_DSH_MAX_REQUEST_IMAGES": "10",
    "KOOKAI_DSH_REASONING_EFFORT": "low",
    "KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO": "0.5",
}


def _is_local_endpoint_env_key(key: str) -> bool:
    return key.startswith(_LOCAL_ENV_PREFIXES) or key in _LOCAL_ENV_EXACT


@contextlib.contextmanager
def isolated_local_env(overrides=None):
    """Pin all local-endpoint env keys to explicit test values, then restore.

    The repo ``.env`` is imported by ``main`` at import time, so tests clear the
    ambient ``KOOKAI_DSH_*`` / ``KOOKAI_DGX1214_*`` / ``KOOKAI_LOCAL_LLM_*``
    values and set only what the test needs.
    """
    saved = {
        key: os.environ.pop(key)
        for key in list(os.environ)
        if _is_local_endpoint_env_key(key)
    }
    os.environ.update(overrides or {})
    try:
        yield
    finally:
        for key in list(os.environ):
            if _is_local_endpoint_env_key(key):
                del os.environ[key]
        os.environ.update(saved)


def _catalog_for(model):
    return {
        "schema_version": 1,
        "catalog_version": "test-dgx1214",
        "default_model": model["id"],
        "models": [model],
    }


class Dgx1214CatalogAndConnectTests(unittest.IsolatedAsyncioTestCase):
    """GET /api/models merging and POST /api/local/connect aggregation."""

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.catalog_path = os.path.join(self.tmp.name, "model_catalog.json")
        self.base_catalog = load_model_catalog(main.BUILTIN_MODEL_CATALOG_PATH)
        save_model_catalog(self.catalog_path, self.base_catalog)
        self.cloud_ids = [
            model["id"]
            for model in self.base_catalog["models"]
            if model["provider"] != "local" and model.get("enabled")
        ]

        self._start_patch("MODEL_CATALOG_PATH", new=self.catalog_path)
        # Keep the runtime catalog isolated from the real .env and from the
        # background model-catalog sync worker.
        self._start_patch("reload_local_env_if_changed", return_value=False)
        self._start_patch("model_catalog_sync_task", return_value=None)
        self._start_patch("notify_dgx1214_env_changed")
        self.discover_local = self._start_patch(
            "discover_local_models", return_value=[PRIMARY_LOCAL_MODEL]
        )
        self.discover_dgx = self._start_patch(
            "discover_dgx1214_models", return_value=[DGX_LOCAL_MODEL]
        )
        # /api/local/connect reports harness info; pin it to a deterministic
        # qwen block so no CLI executable probing happens.
        self._start_patch("should_use_qwen_harness", return_value=False)
        self._start_patch("is_qwen_available", return_value=False)

        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app, client=("127.0.0.1", 1234)),
            base_url="http://kookai.test",
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    def _start_patch(self, target, **kwargs):
        patcher = mock.patch.object(main, target, **kwargs)
        mock_obj = patcher.start()
        self.addCleanup(patcher.stop)
        return mock_obj

    def _local_models(self, models):
        return [model for model in models if model["provider"] == "local"]

    def test_load_runtime_model_catalog_merges_both_local_endpoints(self):
        catalog = main.load_runtime_model_catalog()
        models = catalog["models"]
        local = self._local_models(models)

        # Primary models come first, then DGX; each keeps its endpoint tag.
        self.assertEqual([model["id"] for model in local], ["local-primary", "local-dgx"])
        self.assertEqual(local[0]["local_endpoint"], "primary")
        self.assertEqual(local[1]["local_endpoint"], DGX_ENDPOINT)
        self.assertEqual(local[1]["label"], "DeepSeek-V4.1-Flash-1214 (Local)")
        self.assertEqual(local[1]["cli_model"], "local/DeepSeek-V4.1-Flash-1214")

        # Cloud models are untouched and the stale local set was fully replaced.
        cloud_ids = [model["id"] for model in models if model["provider"] != "local"]
        self.assertEqual(cloud_ids, self.cloud_ids)
        self.assertEqual(len(models), len(self.cloud_ids) + 2)

    async def test_models_endpoint_include_local_gates_both_local_endpoints(self):
        response = await self.client.get("/api/models?include_local=true")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["X-KookAI-Model-Sync"], "cached")
        payload = response.json()
        ids = [model["id"] for model in payload["models"]]
        local_by_id = {
            model["id"]: model
            for model in payload["models"]
            if model["provider"] == "local"
        }
        self.assertEqual(set(local_by_id), {"local-primary", "local-dgx"})
        self.assertEqual(local_by_id["local-primary"]["local_endpoint"], "primary")
        self.assertEqual(local_by_id["local-dgx"]["local_endpoint"], DGX_ENDPOINT)
        self.assertEqual(
            local_by_id["local-dgx"]["capabilities"]["thinking"],
            True,
        )
        for cloud_id in self.cloud_ids:
            self.assertIn(cloud_id, ids)
        self.assertEqual(len(payload["models"]), len(self.cloud_ids) + 2)
        self.assertEqual(payload["default_model"], self.base_catalog["default_model"])

        # Legacy clients (no include_local) must not see either local endpoint.
        for query in ("/api/models", "/api/models?include_local=false"):
            hidden = await self.client.get(query)
            self.assertEqual(hidden.status_code, 200)
            hidden_models = hidden.json()["models"]
            hidden_ids = [model["id"] for model in hidden_models]
            self.assertNotIn("local-primary", hidden_ids)
            self.assertNotIn("local-dgx", hidden_ids)
            self.assertFalse(any(model["provider"] == "local" for model in hidden_models))
            for cloud_id in self.cloud_ids:
                self.assertIn(cloud_id, hidden_ids)
            self.assertEqual(len(hidden_models), len(self.cloud_ids))

    def _connect_env(self):
        return {
            "KOOKAI_LOCAL_LLM_URL": "http://127.0.0.1:1234",
            "KOOKAI_LOCAL_LLM_API_KEY": "",
            "KOOKAI_LOCAL_HARNESS": "qwen",
        }

    async def test_local_connect_aggregates_primary_and_dgx_models(self):
        self.discover_local.return_value = [PRIMARY_LOCAL_MODEL]
        self.discover_dgx.return_value = [DGX_LOCAL_MODEL]
        with isolated_local_env(self._connect_env()):
            response = await self.client.post("/api/local/connect")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["url"], "http://127.0.0.1:1234/v1")
        self.assertEqual(
            data["models"],
            [
                {"id": "local-primary", "label": "Qwen4-35B-A3B (Local)"},
                {"id": "local-dgx", "label": "DeepSeek-V4.1-Flash-1214 (Local)"},
            ],
        )
        # Harness selection logic is unchanged.
        self.assertEqual(data["harness"]["id"], "qwen")
        self.assertEqual(data["harness"]["mode"], "qwen")

        # The endpoint bypasses the discovery cache for the cards, and the
        # runtime catalog merges both endpoints with endpoint tags.
        self.discover_local.assert_any_call(force=True)
        self.discover_dgx.assert_any_call(force=True, wait_seconds=2.0)
        local = self._local_models(data["catalog"]["models"])
        self.assertEqual([model["id"] for model in local], ["local-primary", "local-dgx"])
        self.assertEqual(local[1]["local_endpoint"], DGX_ENDPOINT)

    async def test_local_connect_reports_ready_when_only_dgx_has_models(self):
        self.discover_local.return_value = []
        self.discover_dgx.return_value = [DGX_LOCAL_MODEL]
        with isolated_local_env(self._connect_env()):
            response = await self.client.post("/api/local/connect")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ready")
        self.assertEqual(
            data["models"],
            [{"id": "local-dgx", "label": "DeepSeek-V4.1-Flash-1214 (Local)"}],
        )
        local = self._local_models(data["catalog"]["models"])
        self.assertEqual([model["id"] for model in local], ["local-dgx"])
        self.assertEqual(local[0]["local_endpoint"], DGX_ENDPOINT)

    async def test_local_connect_reports_no_models_when_both_endpoints_empty(self):
        self.discover_local.return_value = []
        self.discover_dgx.return_value = []
        with isolated_local_env(self._connect_env()):
            response = await self.client.post("/api/local/connect")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "no_models")
        self.assertEqual(data["models"], [])
        self.assertFalse(any(model["provider"] == "local" for model in data["catalog"]["models"]))
        self.assertEqual(
            [model["id"] for model in data["catalog"]["models"] if model["provider"] != "local"],
            self.cloud_ids,
        )


class Dgx1214RoutingTests(unittest.TestCase):
    """run_local_llm / run_selected_cli route each local model by local_endpoint."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ws_dir = os.path.join(self.tmp.name, "MyProj")
        os.makedirs(self.ws_dir, exist_ok=True)
        for patcher in (
            mock.patch.object(main, "PROJECTS_ROOTS", (self.tmp.name,)),
            mock.patch.object(
                main,
                "CANONICAL_CONVERSATIONS_FILE",
                os.path.join(self.tmp.name, "conversations.json"),
            ),
            mock.patch.object(
                main,
                "CONVERSATION_METADATA_FILE",
                os.path.join(self.tmp.name, "metadata.json"),
            ),
            mock.patch.object(main, "get_workspace_alignment_context", return_value=""),
            mock.patch.object(main, "convo_id_mapping", {}),
            mock.patch.object(main, "in_memory_chats", {}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _capture_dsh_run(
        self,
        *,
        thinking,
        env_overrides=None,
        dgx_connection=(DGX_TUNNEL_URL, DGX_API_KEY),
        model=DGX_LOCAL_MODEL,
        conversation_id="temp-dgx-1",
    ):
        calls = []

        def fake_run_agent(cmd, cwd_path, **kwargs):
            # Read the --patch file while run_dsh_local_cli's context is alive.
            patch_path = cmd[cmd.index("--patch") + 1]
            with open(patch_path, encoding="utf-8") as stream:
                patch_rows = json.load(stream)
            calls.append(
                {
                    "cmd": list(cmd),
                    "cwd": cwd_path,
                    "stdin": kwargs.get("stdin_text", ""),
                    "env": dict(kwargs.get("env") or {}),
                    "patch": patch_rows,
                }
            )
            sid = "dgx-session-1"
            out = "\n".join(
                [
                    json.dumps({"type": "session", "sessionId": sid, "cwd": cwd_path}),
                    json.dumps(
                        {
                            "type": "final",
                            "sessionId": sid,
                            "reason": {"kind": "completed"},
                            "text": "DGX reply",
                        }
                    ),
                ]
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        with (
            isolated_local_env(env_overrides),
            mock.patch.object(
                main, "load_runtime_model_catalog", return_value=_catalog_for(model)
            ),
            mock.patch.object(main, "should_use_claude_local_harness", return_value=False),
            mock.patch.object(main, "should_use_dsh_harness", return_value=True),
            mock.patch.object(main, "should_use_qwen_harness", return_value=False),
            mock.patch.object(
                main, "resolve_dsh_executable", return_value="/usr/local/bin/dsh"
            ),
            mock.patch.object(
                main, "dgx1214_connection", return_value=dgx_connection
            ) as dgx_conn,
            mock.patch.object(
                main, "run_agent_command", side_effect=fake_run_agent
            ) as run_agent,
        ):
            reply, cid = main.run_local_llm(
                "hello",
                model["id"],
                conversation_id,
                "MyProj",
                thinking=thinking,
                target="Sandbox",
            )
        return reply, cid, calls, run_agent, dgx_conn

    @staticmethod
    def _provider_from_patch(patch_rows):
        by_id = {row["id"]: row for row in patch_rows}
        return by_id["llm-pi-ai"]["config"]["providers"][dsh_backend.DSH_LOCAL_PROVIDER_ID], by_id

    def test_dgx_route_uses_tunnel_and_verified_cluster_dsh_profile(self):
        reply, cid, calls, run_agent, dgx_conn = self._capture_dsh_run(
            thinking=True, env_overrides=dict(PRIMARY_DSH_AMBIENT)
        )

        self.assertEqual(reply, "DGX reply")
        self.assertEqual(cid, "local_dsh_dgx-session-1")
        run_agent.assert_called_once()
        dgx_conn.assert_called_once_with(wait_seconds=5.0)
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertIn("--patch", call["cmd"])
        self.assertEqual(call["cwd"], self.ws_dir)
        self.assertIn("hello", call["stdin"])

        provider, by_id = self._provider_from_patch(call["patch"])
        # The tunnel URL/key are used, never the primary endpoint's.
        self.assertEqual(provider["baseURL"], DGX_TUNNEL_URL)
        self.assertEqual(provider["apiKeyEnv"], dsh_backend.DSH_LOCAL_API_KEY_ENV)
        self.assertNotEqual(provider["baseURL"], PRIMARY_DSH_AMBIENT["KOOKAI_LOCAL_LLM_URL"])
        self.assertNotIn(DGX_API_KEY, json.dumps(call["patch"]))
        self.assertNotIn("KOOKAI_DGX1214_", json.dumps(call["patch"]))

        # Verified DGX 1214 cluster overlay; generic Qwen4 tuning is overridden.
        self.assertEqual(
            provider["compat"],
            {
                "supportsDeveloperRole": False,
                "maxTokensField": "max_tokens",
                "requiresReasoningContentOnAssistantMessages": True,
                "thinkingFormat": "chat-template",
                "chatTemplateKwargs": {
                    "enable_thinking": {"$var": "thinking.enabled"},
                    "reasoning_effort": {"$var": "thinking.effort", "omitWhenOff": True},
                },
            },
        )
        self.assertEqual(provider["defaultContextWindow"], 1048576)
        self.assertEqual(provider["defaultMaxTokens"], 32768)
        self.assertEqual(provider["timeoutMs"], 2400000)
        self.assertEqual(provider["streamIdleTimeoutMs"], 1800000)
        self.assertEqual(provider["cacheRetention"], "long")
        self.assertEqual(provider["maxRequestImageBytes"], 41943040)
        self.assertEqual(provider["maxRequestImages"], 50)
        self.assertEqual(provider["retryPolicy"], {"mode": "normal", "maxRetries": 2})

        model_entry = provider["models"][0]
        self.assertEqual(model_entry["id"], "DeepSeek-V4.1-Flash-1214")
        self.assertEqual(model_entry["contextWindow"], 1048576)
        self.assertNotIn("maxTokens", model_entry)
        self.assertEqual(model_entry["input"], ["text", "image"])
        self.assertEqual(
            model_entry["reasoningEfforts"],
            {"off": None, "low": "low", "medium": "medium", "high": "high"},
        )
        # Shared settings without a DGX default (reasoning effort, compaction)
        # are inherited from the base env rather than dropped.
        self.assertEqual(by_id["agent-default-model"]["config"]["reasoningEffort"], "low")
        self.assertEqual(by_id["compaction-basic"]["config"]["thresholdRatio"], 0.5)

        # Subprocess environment: DGX key + loopback proxy bypass; the patch
        # references the key only through apiKeyEnv.
        env = call["env"]
        self.assertEqual(env[dsh_backend.DSH_LOCAL_API_KEY_ENV], DGX_API_KEY)
        self.assertIn("127.0.0.1", env["NO_PROXY"].split(","))
        self.assertIn("127.0.0.1", env["no_proxy"].split(","))

        # Thinking off: the same profile, with the default effort forced to off.
        reply_off, cid_off, calls_off, _, _ = self._capture_dsh_run(
            thinking=False,
            env_overrides=dict(PRIMARY_DSH_AMBIENT),
            conversation_id="temp-dgx-2",
        )
        self.assertEqual(reply_off, "DGX reply")
        self.assertEqual(cid_off, "local_dsh_dgx-session-1")
        self.assertEqual(len(calls_off), 1)
        provider_off, by_id_off = self._provider_from_patch(calls_off[0]["patch"])
        self.assertEqual(by_id_off["agent-default-model"]["config"]["reasoningEffort"], "off")
        self.assertEqual(
            provider_off["models"][0]["reasoningEfforts"],
            {"off": None, "low": "low", "medium": "medium", "high": "high"},
        )
        self.assertEqual(
            calls_off[0]["env"][dsh_backend.DSH_LOCAL_API_KEY_ENV], DGX_API_KEY
        )

    def test_dgx_dsh_overrides_apply_only_to_dgx_endpoint(self):
        env_overrides = dict(PRIMARY_DSH_AMBIENT)
        env_overrides.update(
            {
                "KOOKAI_DGX1214_DSH_CONTEXT_WINDOW": "524288",
                "KOOKAI_DGX1214_DSH_REASONING_EFFORT": "high",
                "KOOKAI_DGX1214_DSH_MAX_REQUEST_IMAGES": "25",
            }
        )
        reply, _, calls, _, _ = self._capture_dsh_run(
            thinking=True, env_overrides=env_overrides
        )
        self.assertEqual(reply, "DGX reply")
        provider, by_id = self._provider_from_patch(calls[0]["patch"])
        self.assertEqual(provider["defaultContextWindow"], 524288)
        self.assertEqual(provider["models"][0]["contextWindow"], 524288)
        self.assertEqual(by_id["agent-default-model"]["config"]["reasoningEffort"], "high")
        self.assertEqual(provider["maxRequestImages"], 25)
        # Non-overridden DGX defaults still win over the generic tuning.
        self.assertEqual(provider["retryPolicy"], {"mode": "normal", "maxRetries": 2})
        self.assertEqual(provider["compat"]["thinkingFormat"], "chat-template")

    def test_primary_route_keeps_openai_profile_and_dgx_values_do_not_leak(self):
        # Only the primary endpoint's own tuning is configured; none of the
        # DGX-only defaults (or its tunnel) may appear in this patch.
        env_overrides = {
            "KOOKAI_LOCAL_LLM_URL": "http://127.0.0.1:1234/v1",
            "KOOKAI_LOCAL_LLM_API_KEY": "local",
            "KOOKAI_DSH_THINKING_FORMAT": "openai",
            "KOOKAI_DSH_CONTEXT_WINDOW": "262144",
            "KOOKAI_DSH_REASONING_EFFORT": "medium",
        }
        reply, cid, calls, run_agent, dgx_conn = self._capture_dsh_run(
            thinking=True,
            env_overrides=env_overrides,
            model=PRIMARY_LOCAL_MODEL,
            conversation_id="temp-primary-1",
        )

        self.assertEqual(reply, "DGX reply")
        self.assertEqual(cid, "local_dsh_dgx-session-1")
        run_agent.assert_called_once()
        # A primary local model must never consult the DGX tunnel.
        dgx_conn.assert_not_called()
        self.assertEqual(len(calls), 1)
        provider, by_id = self._provider_from_patch(calls[0]["patch"])

        self.assertEqual(provider["baseURL"], "http://127.0.0.1:1234/v1")
        self.assertEqual(provider["apiKeyEnv"], dsh_backend.DSH_LOCAL_API_KEY_ENV)
        self.assertEqual(provider["compat"]["thinkingFormat"], "openai")
        self.assertNotIn("chatTemplateKwargs", provider["compat"])
        self.assertNotIn("supportsReasoningContentOnAssistantMessages", provider["compat"])

        model_entry = provider["models"][0]
        self.assertEqual(model_entry["id"], "Qwen4-35B-A3B")
        self.assertEqual(model_entry["contextWindow"], 262144)
        self.assertEqual(model_entry["maxTokens"], dsh_backend.DEFAULT_DSH_MAX_TOKENS)
        self.assertEqual(model_entry["input"], ["text"])
        self.assertEqual(
            model_entry["reasoningEfforts"],
            {"off": "none", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"},
        )
        self.assertEqual(by_id["agent-default-model"]["config"]["reasoningEffort"], "medium")

        # None of the DGX-only provider defaults may leak into the primary patch.
        for dgx_only in (
            "defaultContextWindow",
            "defaultMaxTokens",
            "cacheRetention",
            "timeoutMs",
            "maxRequestImageBytes",
            "maxRequestImages",
            "retryPolicy",
        ):
            self.assertNotIn(dgx_only, provider)

        env = calls[0]["env"]
        self.assertEqual(env[dsh_backend.DSH_LOCAL_API_KEY_ENV], "local")
        self.assertIn("127.0.0.1", env["NO_PROXY"].split(","))
        self.assertNotIn(DGX_API_KEY, json.dumps(env))
        self.assertNotIn(DGX_API_KEY, json.dumps(calls[0]["patch"]))

    def test_missing_dgx_tunnel_fails_locally_without_cloud_failover(self):
        with (
            isolated_local_env(
                {
                    "KOOKAI_LOCAL_LLM_URL": "http://127.0.0.1:1234/v1",
                    "KOOKAI_LOCAL_LLM_API_KEY": "local",
                }
            ),
            mock.patch.object(
                main, "load_runtime_model_catalog", return_value=_catalog_for(DGX_LOCAL_MODEL)
            ),
            mock.patch.object(main, "should_use_claude_local_harness", return_value=False),
            mock.patch.object(main, "should_use_dsh_harness", return_value=True),
            mock.patch.object(main, "should_use_qwen_harness", return_value=False),
            mock.patch.object(
                main, "resolve_dsh_executable", return_value="/usr/local/bin/dsh"
            ),
            mock.patch.object(main, "dgx1214_connection", return_value=None) as dgx_conn,
            mock.patch.object(main, "run_agent_command") as run_agent,
            mock.patch.object(main, "is_provider_available") as available,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                main.run_local_llm(
                    "hello", "local-dgx", "temp-dgx-missing", "MyProj", thinking=True
                )
            self.assertIn("DGX 1214 local endpoint is unavailable", str(ctx.exception))
            self.assertIn("SSH tunnel", str(ctx.exception))
            run_agent.assert_not_called()
            dgx_conn.assert_called_once_with(wait_seconds=5.0)

            # run_selected_cli turns the same failure into a local error reply
            # and never enters cloud provider failover.
            reply, cid = main.run_selected_cli(
                "hello",
                "local-dgx",
                "conv-dgx-missing",
                "Sandbox",
                "MyProj",
                provider="local",
            )
            self.assertEqual(cid, "conv-dgx-missing")
            self.assertIn("DGX 1214 local endpoint is unavailable", reply)
            self.assertIn("Execution Error", reply)
            available.assert_not_called()
            run_agent.assert_not_called()
            self.assertEqual(dgx_conn.call_count, 2)

    def test_dgx_model_routes_tunnel_url_to_qwen_and_claude_harnesses(self):
        primary_env = {
            "KOOKAI_LOCAL_LLM_URL": "http://127.0.0.1:1234/v1",
            "KOOKAI_LOCAL_LLM_API_KEY": "local",
        }
        stdout = "\n".join(
            [
                json.dumps({"type": "system", "subtype": "init", "session_id": "dgx-session-1"}),
                json.dumps(
                    {
                        "type": "result",
                        "subtype": "success",
                        "is_error": False,
                        "session_id": "dgx-session-1",
                        "result": "DGX harness reply",
                    }
                ),
            ]
        )
        captured = []

        def fake_run_agent(cmd, cwd_path, **kwargs):
            captured.append({"cmd": list(cmd), "env": dict(kwargs.get("env") or {})})
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

        # Qwen Code harness: OpenAI-compatible env points at the tunnel.
        with (
            isolated_local_env(primary_env),
            mock.patch.object(
                main, "load_runtime_model_catalog", return_value=_catalog_for(DGX_LOCAL_MODEL)
            ),
            mock.patch.object(main, "should_use_claude_local_harness", return_value=False),
            mock.patch.object(main, "should_use_dsh_harness", return_value=False),
            mock.patch.object(main, "should_use_qwen_harness", return_value=True),
            mock.patch.object(
                main, "resolve_qwen_executable", return_value="/usr/local/bin/qwen"
            ),
            mock.patch.object(
                main, "dgx1214_connection", return_value=(DGX_TUNNEL_URL, DGX_API_KEY)
            ) as dgx_conn,
            mock.patch.object(main, "run_agent_command", side_effect=fake_run_agent),
        ):
            reply, cid = main.run_local_llm(
                "hello", "local-dgx", "temp-dgx-qwen", "MyProj", thinking=True
            )
        self.assertEqual(reply, "DGX harness reply")
        self.assertEqual(cid, "local_qwen_dgx-session-1")
        dgx_conn.assert_called_once_with(wait_seconds=5.0)
        qwen_env = captured[-1]["env"]
        self.assertEqual(qwen_env["OPENAI_BASE_URL"], DGX_TUNNEL_URL)
        self.assertEqual(qwen_env["OPENAI_API_KEY"], DGX_API_KEY)
        self.assertEqual(qwen_env["OPENAI_MODEL"], "DeepSeek-V4.1-Flash-1214")

        # Claude Code harness: Anthropic-compatible env points at the tunnel.
        captured.clear()
        with (
            isolated_local_env(primary_env),
            mock.patch.object(
                main, "load_runtime_model_catalog", return_value=_catalog_for(DGX_LOCAL_MODEL)
            ),
            mock.patch.object(main, "should_use_claude_local_harness", return_value=True),
            mock.patch.object(main, "should_use_dsh_harness", return_value=False),
            mock.patch.object(main, "should_use_qwen_harness", return_value=False),
            mock.patch.object(
                main, "resolve_claude_executable", return_value="/usr/local/bin/claude"
            ),
            mock.patch.object(
                main, "dgx1214_connection", return_value=(DGX_TUNNEL_URL, DGX_API_KEY)
            ) as dgx_conn,
            mock.patch.object(main, "run_agent_command", side_effect=fake_run_agent),
        ):
            reply, cid = main.run_local_llm(
                "hello", "local-dgx", "temp-dgx-claude", "MyProj", thinking=True
            )
        self.assertEqual(reply, "DGX harness reply")
        self.assertEqual(cid, "local_claude_dgx-session-1")
        dgx_conn.assert_called_once_with(wait_seconds=5.0)
        claude_env = captured[-1]["env"]
        self.assertEqual(claude_env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:19999")
        self.assertEqual(claude_env["ANTHROPIC_AUTH_TOKEN"], DGX_API_KEY)
        self.assertEqual(claude_env["ANTHROPIC_API_KEY"], DGX_API_KEY)


class Dgx1214HotReloadTests(unittest.TestCase):
    """KOOKAI_DGX1214_* keys participate in local .env hot reload."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.orig_mtime_ns = main._local_env_file_mtime_ns
        self.orig_keys = set(main._local_env_file_keys)
        self.addCleanup(self._restore_env_state)

    def _restore_env_state(self):
        main._local_env_file_mtime_ns = self.orig_mtime_ns
        main._local_env_file_keys = self.orig_keys

    def _write_env(self, text):
        env_path = Path(self.tmp.name) / ".env"
        env_path.write_text(text, encoding="utf-8")
        return env_path

    @staticmethod
    def _bump_mtime(env_path, delta_ns=1_000_000_000):
        stat = env_path.stat()
        os.utime(env_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + delta_ns))

    def test_dgx_env_keys_hot_reload_and_notify_the_manager(self):
        env_path = self._write_env(
            "KOOKAI_DGX1214_ENABLED=1\n"
            "KOOKAI_DGX1214_SSH_HOST=super@192.168.1.200\n"
            "KOOKAI_DGX1214_DSH_REASONING_EFFORT=high\n"
            "KOOKAI_DSH_CONTEXT_WINDOW=262144\n"
        )
        main._local_env_file_mtime_ns = None
        main._local_env_file_keys = set()
        with (
            isolated_local_env(),
            mock.patch.object(main, "ENV_FILE_PATH", env_path),
            mock.patch.object(main, "clear_local_discovery_cache") as clear_cache,
            mock.patch.object(main, "notify_dgx1214_env_changed") as notify,
        ):
            self.assertTrue(main.reload_local_env_if_changed())
            self.assertEqual(os.environ["KOOKAI_DGX1214_ENABLED"], "1")
            self.assertEqual(os.environ["KOOKAI_DGX1214_SSH_HOST"], "super@192.168.1.200")
            self.assertEqual(os.environ["KOOKAI_DGX1214_DSH_REASONING_EFFORT"], "high")
            self.assertEqual(os.environ["KOOKAI_DSH_CONTEXT_WINDOW"], "262144")
            self.assertEqual(
                main._local_env_file_keys,
                {
                    "KOOKAI_DGX1214_ENABLED",
                    "KOOKAI_DGX1214_SSH_HOST",
                    "KOOKAI_DGX1214_DSH_REASONING_EFFORT",
                    "KOOKAI_DSH_CONTEXT_WINDOW",
                },
            )
            clear_cache.assert_called_once()
            notify.assert_called_once()

            # Unchanged mtime: no reload, no extra cache clear or notification.
            self.assertFalse(main.reload_local_env_if_changed())
            clear_cache.assert_called_once()
            notify.assert_called_once()

            # Removing a DGX key pops it from the process env; new prefix keys
            # (including ones not listed in LOCAL_ENV_RELOAD_KEYS) are picked up.
            env_path.write_text(
                "KOOKAI_DGX1214_ENABLED=0\n"
                "KOOKAI_DGX1214_LOCAL_PORT=0\n"
                "KOOKAI_DGX1214_FUTURE_SETTING=x\n"
                "KOOKAI_DSH_CONTEXT_WINDOW=262144\n",
                encoding="utf-8",
            )
            self._bump_mtime(env_path)
            self.assertTrue(main.reload_local_env_if_changed())
            self.assertEqual(os.environ["KOOKAI_DGX1214_ENABLED"], "0")
            self.assertEqual(os.environ["KOOKAI_DGX1214_LOCAL_PORT"], "0")
            self.assertEqual(os.environ["KOOKAI_DGX1214_FUTURE_SETTING"], "x")
            for removed in (
                "KOOKAI_DGX1214_SSH_HOST",
                "KOOKAI_DGX1214_DSH_REASONING_EFFORT",
            ):
                self.assertNotIn(removed, os.environ)
                self.assertNotIn(removed, main._local_env_file_keys)
            self.assertEqual(clear_cache.call_count, 2)
            self.assertEqual(notify.call_count, 2)

    def test_persist_dgx_env_var_tracks_prefix_and_notifies(self):
        env_path = self._write_env("KOOKAI_LOCAL_LLM_URL=http://127.0.0.1:1234/v1\n")
        main._local_env_file_mtime_ns = env_path.stat().st_mtime_ns
        main._local_env_file_keys = {"KOOKAI_LOCAL_LLM_URL"}
        with (
            isolated_local_env(),
            mock.patch.object(main, "ENV_FILE_PATH", env_path),
            mock.patch.object(main, "clear_local_discovery_cache") as clear_cache,
            mock.patch.object(main, "notify_dgx1214_env_changed") as notify,
        ):
            main._persist_local_env_var(
                "KOOKAI_DGX1214_SSH_HOST", "super@192.168.1.200", env_path
            )
            self.assertEqual(os.environ["KOOKAI_DGX1214_SSH_HOST"], "super@192.168.1.200")
            self.assertIn("KOOKAI_DGX1214_SSH_HOST", main._local_env_file_keys)
            saved = env_path.read_text(encoding="utf-8")
            self.assertIn("KOOKAI_DGX1214_SSH_HOST=super@192.168.1.200", saved)
            self.assertIn("KOOKAI_LOCAL_LLM_URL=http://127.0.0.1:1234/v1", saved)
            clear_cache.assert_called_once()
            notify.assert_called_once()

    def test_load_env_file_tracks_dgx_prefix_keys(self):
        env_path = self._write_env(
            "KOOKAI_DGX1214_ENABLED=1\n"
            "KOOKAI_DGX1214_SSH_HOST=super@192.168.1.200\n"
            "GROQ_API_KEY=not-a-local-key\n"
        )
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            isolated_local_env(),
            mock.patch.object(main, "ENV_FILE_PATH", env_path),
        ):
            main._load_env_file()
            self.assertIn("KOOKAI_DGX1214_ENABLED", main._local_env_file_keys)
            self.assertIn("KOOKAI_DGX1214_SSH_HOST", main._local_env_file_keys)
            self.assertNotIn("GROQ_API_KEY", main._local_env_file_keys)
            self.assertEqual(os.environ["KOOKAI_DGX1214_ENABLED"], "1")
            self.assertEqual(os.environ["KOOKAI_DGX1214_SSH_HOST"], "super@192.168.1.200")


if __name__ == "__main__":
    unittest.main()
