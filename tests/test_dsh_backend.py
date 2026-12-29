import asyncio
import json
import os
import subprocess
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import cli_manager
import dsh_backend
import local_backend
import main
import qwen_backend


class DshBackendUnitTests(unittest.TestCase):
    def test_build_dsh_command_sandbox_real_and_resume(self):
        sandbox_cmd = dsh_backend.build_dsh_command(
            "/Users/kai/.local/bin/dsh",
            "/tmp/kookai-dsh/patch.yml",
            target="Sandbox",
            conversation_id="temp-123",
        )
        self.assertEqual(
            sandbox_cmd,
            [
                "/Users/kai/.local/bin/dsh",
                "--profile",
                "headless",
                "--patch",
                "/tmp/kookai-dsh/patch.yml",
                "--permission-mode",
                "workspace-write",
                "--approval-policy",
                "never",
                "--json",
                "-",
            ],
        )

        for non_dsh_cid in ("local_abc123", "local_qwen_ses-1", "local_dsh_", None):
            cmd = dsh_backend.build_dsh_command(
                "/Users/kai/.local/bin/dsh",
                "/tmp/patch.yml",
                target="Sandbox",
                conversation_id=non_dsh_cid,
            )
            self.assertNotIn("--session-id", cmd)

        real_cmd = dsh_backend.build_dsh_command(
            "/Users/kai/.local/bin/dsh",
            "/tmp/patch.yml",
            target="Real",
            conversation_id="local_dsh_session-999",
        )
        self.assertEqual(real_cmd[real_cmd.index("--permission-mode") + 1], "danger-full-access")
        self.assertEqual(real_cmd[real_cmd.index("--approval-policy") + 1], "never")
        self.assertEqual(real_cmd[real_cmd.index("--session-id") + 1], "session-999")
        self.assertEqual(real_cmd[-1], "-")

    def test_build_dsh_environment_isolates_local_key_from_cloud_keys(self):
        with mock.patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-cloud-secret", "DEEPSEEK_API_KEY": "ds-cloud-secret"},
            clear=False,
        ):
            env = dsh_backend.build_dsh_environment(
                "http://127.0.0.1:11434/v1",
                "inkling-2-mini:latest",
            )
            self.assertEqual(env[dsh_backend.DSH_LOCAL_API_KEY_ENV], "local")
            self.assertEqual(env["NO_BROWSER"], "1")
            self.assertEqual(env["OPENAI_API_KEY"], "sk-cloud-secret")
            self.assertEqual(env["DEEPSEEK_API_KEY"], "ds-cloud-secret")

            env_with_key = dsh_backend.build_dsh_environment(
                "http://127.0.0.1:11434/v1",
                "inkling-2-mini:latest",
                api_key="local-secret-xyz",
            )
            self.assertEqual(env_with_key[dsh_backend.DSH_LOCAL_API_KEY_ENV], "local-secret-xyz")

    def test_dsh_patch_file_structure_thinking_overrides_and_cleanup(self):
        patch_paths = []
        for thinking, expected_effort in ((True, "low"), (False, "off")):
            with dsh_backend.dsh_patch_file(
                "http://127.0.0.1:11434/v1",
                "inkling-2-mini:latest",
                thinking=thinking,
                env={},
            ) as path:
                patch_paths.append(path)
                with open(path, encoding="utf-8") as stream:
                    rows = json.load(stream)
                by_id = {row["id"]: row for row in rows}
                self.assertTrue(by_id["session-title-llm"]["disabled"])
                provider = by_id["llm-pi-ai"]["config"]["providers"][dsh_backend.DSH_LOCAL_PROVIDER_ID]
                self.assertEqual(provider["api"], "openai-completions")
                self.assertEqual(provider["baseURL"], "http://127.0.0.1:11434/v1")
                self.assertEqual(provider["apiKeyEnv"], dsh_backend.DSH_LOCAL_API_KEY_ENV)
                self.assertEqual(provider["streamIdleTimeoutMs"], dsh_backend.DEFAULT_DSH_STREAM_IDLE_TIMEOUT_MS)
                self.assertEqual(
                    provider["compat"],
                    {
                        "supportsStore": False,
                        "supportsReasoningEffort": True,
                        "thinkingFormat": "openai",
                    },
                )
                model_entry = provider["models"][0]
                self.assertEqual(model_entry["id"], "inkling-2-mini:latest")
                self.assertEqual(model_entry["contextWindow"], dsh_backend.DEFAULT_DSH_CONTEXT_WINDOW)
                self.assertEqual(model_entry["maxTokens"], dsh_backend.DEFAULT_DSH_MAX_TOKENS)
                self.assertEqual(
                    model_entry["reasoningEfforts"],
                    {"off": "none", "low": "low", "medium": "medium", "high": "high"},
                )
                self.assertEqual(
                    by_id["agent-default-model"]["config"],
                    {
                        "provider": dsh_backend.DSH_LOCAL_PROVIDER_ID,
                        "model": "inkling-2-mini:latest",
                        "reasoningEffort": expected_effort,
                    },
                )
            self.assertFalse(os.path.exists(patch_paths[-1]))

        with dsh_backend.dsh_patch_file(
            "http://127.0.0.1:11434/v1",
            "plain-model:latest",
            thinking=None,
            env={
                "KOOKAI_DSH_CONTEXT_WINDOW": "65536",
                "KOOKAI_DSH_MAX_TOKENS": "4096",
                "KOOKAI_DSH_STREAM_IDLE_TIMEOUT_MS": "900000",
            },
        ) as path:
            with open(path, encoding="utf-8") as stream:
                rows = json.load(stream)
            by_id = {row["id"]: row for row in rows}
            provider = by_id["llm-pi-ai"]["config"]["providers"][dsh_backend.DSH_LOCAL_PROVIDER_ID]
            self.assertEqual(provider["compat"], {"supportsStore": False})
            self.assertEqual(provider["streamIdleTimeoutMs"], 900000)
            model_entry = provider["models"][0]
            self.assertEqual(model_entry["contextWindow"], 65536)
            self.assertEqual(model_entry["maxTokens"], 4096)
            self.assertNotIn("reasoningEfforts", model_entry)
            self.assertEqual(
                by_id["agent-default-model"]["config"],
                {"provider": dsh_backend.DSH_LOCAL_PROVIDER_ID, "model": "plain-model:latest"},
            )

        # Verify nested isolation & cleanup on failure
        with dsh_backend.dsh_patch_file("http://127.0.0.1:11434/v1", "m", thinking=False) as first:
            with self.assertRaises(RuntimeError):
                with dsh_backend.dsh_patch_file("http://127.0.0.1:11434/v1", "m", thinking=True) as second:
                    self.assertNotEqual(first, second)
                    self.assertTrue(os.path.exists(first))
                    self.assertTrue(os.path.exists(second))
                    raise RuntimeError("boom")
            self.assertFalse(os.path.exists(second))
            self.assertTrue(os.path.exists(first))
        self.assertFalse(os.path.exists(first))

    def test_dsh_patch_document_vision_input_and_overrides(self):
        def model_input(raw_model_id, *, vision=None, env=None):
            rows = dsh_backend.build_dsh_patch_document(
                "http://192.168.1.200:8000/v1",
                raw_model_id,
                vision=vision,
                env=env,
            )
            return rows[1]["config"]["providers"][dsh_backend.DSH_LOCAL_PROVIDER_ID]["models"][0]["input"]

        self.assertEqual(model_input("deepseek-ai/DeepSeek-V4-Flash-Vision-Exp"), ["text", "image"])
        self.assertEqual(model_input("inkling-2-mini:latest"), ["text"])
        self.assertEqual(model_input("plain-model:latest", vision=True), ["text", "image"])
        self.assertEqual(model_input("deepseek-ai/DeepSeek-V4-Flash-Vision-Exp", vision=False), ["text"])
        self.assertEqual(model_input("plain-model:latest", vision=False, env={"KOOKAI_LOCAL_VISION": "1"}), ["text", "image"])
        self.assertEqual(model_input("deepseek-ai/DeepSeek-V4-Flash-Vision-Exp", vision=True, env={"KOOKAI_LOCAL_VISION": "0"}), ["text"])

    def test_dsh_patch_document_deepseek_v4_long_context_chat_template(self):
        rows = dsh_backend.build_dsh_patch_document(
            "http://192.168.1.200:8000/v1",
            "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp",
            thinking=True,
            vision=True,
            env={},
        )
        by_id = {row["id"]: row for row in rows}
        provider = by_id["llm-pi-ai"]["config"]["providers"][dsh_backend.DSH_LOCAL_PROVIDER_ID]
        self.assertEqual(provider["defaultContextWindow"], 1048576)
        self.assertEqual(provider["defaultMaxTokens"], 131072)
        self.assertEqual(provider["cacheRetention"], "long")
        self.assertEqual(provider["timeoutMs"], 2400000)
        self.assertEqual(provider["streamIdleTimeoutMs"], 1800000)
        self.assertEqual(provider["maxRequestImageBytes"], 41943040)
        self.assertEqual(provider["maxRequestImages"], 100)
        self.assertEqual(provider["retryPolicy"], {"mode": "normal", "maxRetries": 2})
        self.assertEqual(
            provider["compat"],
            {
                "supportsDeveloperRole": False,
                "maxTokensField": "max_tokens",
                "requiresReasoningContentOnAssistantMessages": True,
                "thinkingFormat": "chat-template",
                "chatTemplateKwargs": {
                    "thinking": {"$var": "thinking.enabled"},
                    "reasoning_effort": {"$var": "thinking.effort", "omitWhenOff": True},
                },
            },
        )
        model_entry = provider["models"][0]
        self.assertEqual(model_entry["contextWindow"], 1048576)
        self.assertNotIn("maxTokens", model_entry)
        self.assertEqual(model_entry["input"], ["text", "image"])
        self.assertEqual(
            model_entry["reasoningEfforts"],
            {"off": None, "low": "low", "medium": "medium", "high": "high"},
        )
        self.assertEqual(by_id["agent-default-model"]["config"]["reasoningEffort"], "low")

        rows_off = dsh_backend.build_dsh_patch_document(
            "http://192.168.1.200:8000/v1",
            "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp",
            thinking=False,
            env={},
        )
        self.assertEqual(rows_off[2]["config"]["reasoningEffort"], "off")

    def test_dsh_patch_document_chat_template_thinking_key_default_and_override(self):
        def provider_for(env):
            rows = dsh_backend.build_dsh_patch_document(
                "http://192.168.1.200:8000/v1",
                "DeepSeek-V4.1-Flash-1214",
                thinking=True,
                vision=True,
                env=env,
            )
            by_id = {row["id"]: row for row in rows}
            return by_id["llm-pi-ai"]["config"]["providers"][dsh_backend.DSH_LOCAL_PROVIDER_ID]

        # Default: the key stays "thinking" so existing cluster behavior is unchanged.
        default_provider = provider_for({})
        self.assertEqual(
            default_provider["compat"]["chatTemplateKwargs"],
            {
                "thinking": {"$var": "thinking.enabled"},
                "reasoning_effort": {"$var": "thinking.effort", "omitWhenOff": True},
            },
        )
        self.assertEqual(
            list(default_provider["compat"]["chatTemplateKwargs"].keys()),
            ["thinking", "reasoning_effort"],
        )
        # Unrelated env vars must not change the default key.
        unrelated_provider = provider_for({"KOOKAI_DSH_CONTEXT_WINDOW": "1048576"})
        self.assertEqual(
            unrelated_provider["compat"]["chatTemplateKwargs"]["thinking"],
            {"$var": "thinking.enabled"},
        )

        # Override: DGX 1214 server template wants `enable_thinking`; only the key changes.
        override_provider = provider_for({"KOOKAI_DSH_CHAT_TEMPLATE_THINKING_KEY": "enable_thinking"})
        self.assertEqual(
            override_provider["compat"],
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
        self.assertEqual(
            list(override_provider["compat"]["chatTemplateKwargs"].keys()),
            ["enable_thinking", "reasoning_effort"],
        )
        self.assertNotIn("thinking", override_provider["compat"]["chatTemplateKwargs"])
        self.assertEqual(
            override_provider["models"][0]["reasoningEfforts"],
            default_provider["models"][0]["reasoningEfforts"],
        )
        self.assertEqual(
            override_provider["models"][0]["reasoningEfforts"],
            {"off": None, "low": "low", "medium": "medium", "high": "high"},
        )

        # Whitespace is stripped; blank/whitespace-only falls back to "thinking".
        stripped_provider = provider_for({"KOOKAI_DSH_CHAT_TEMPLATE_THINKING_KEY": " enable_thinking "})
        self.assertEqual(
            list(stripped_provider["compat"]["chatTemplateKwargs"].keys()),
            ["enable_thinking", "reasoning_effort"],
        )
        for blank in ("", "   "):
            blank_provider = provider_for({"KOOKAI_DSH_CHAT_TEMPLATE_THINKING_KEY": blank})
            self.assertEqual(
                list(blank_provider["compat"]["chatTemplateKwargs"].keys()),
                ["thinking", "reasoning_effort"],
            )

    def test_build_dsh_environment_adds_no_proxy_and_preload_and_command_add_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            preload = os.path.join(tmp, "undici-long-context.mjs")
            with open(preload, "w", encoding="utf-8") as fh:
                fh.write("// preload\n")
            with mock.patch.dict(
                os.environ,
                {"NO_PROXY": "corp.local", "NODE_OPTIONS": "", "KOOKAI_DSH_UNDICI_PRELOAD": preload},
                clear=False,
            ):
                env = dsh_backend.build_dsh_environment(
                    "http://192.168.1.200:8000/v1",
                    "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp",
                    api_key="123",
                )
            self.assertIn("192.168.1.200", env["NO_PROXY"].split(","))
            self.assertIn("127.0.0.1", env["NO_PROXY"].split(","))
            self.assertIn("corp.local", env["NO_PROXY"].split(","))
            self.assertIn("--import ", env["NODE_OPTIONS"])
            self.assertIn("undici-long-context.mjs", env["NODE_OPTIONS"])

            cmd = dsh_backend.build_dsh_command(
                "/Users/kai/.local/bin/dsh",
                "/tmp/patch.yml",
                target="Sandbox",
                add_dirs=[tmp, tmp],
            )
            self.assertEqual(cmd.count("--add-dir"), 1)
            self.assertEqual(cmd[cmd.index("--add-dir") + 1], os.path.abspath(tmp))
            self.assertEqual(cmd[-1], "-")

    def test_parse_dsh_stream_json_events_fallbacks_and_error_dedupe(self):
        output = "\n".join([
            "not json line",
            json.dumps({"type": "session", "sessionId": "session-42", "cwd": "/tmp/ws"}),
            json.dumps({"type": "thinking", "text": "private chain of thought"}),
            json.dumps({"type": "text", "text": "Intermediate status"}),
            json.dumps({"type": "tool_call", "callId": "c1", "tool": "read", "input": {"file_path": "a.txt"}}),
            json.dumps({"type": "tool_result", "callId": "c1", "status": "completed", "result": "ok"}),
            json.dumps({"type": "text", "text": "Final summary"}),
            json.dumps({"type": "status", "phase": "turn_end", "turn": 1, "reason": {"kind": "completed"}}),
            json.dumps({"type": "final", "sessionId": "session-42", "reason": {"kind": "completed"}, "text": "Done editing a.txt."}),
        ])
        parsed = dsh_backend.parse_dsh_stream_json(output)
        self.assertEqual(parsed["session_id"], "session-42")
        self.assertEqual(parsed["final_message"], "Done editing a.txt.")
        self.assertEqual(parsed["errors"], [])

        fallback_only = "\n".join([
            json.dumps({"type": "session", "sessionId": "session-77"}),
            json.dumps({"type": "text", "text": "Step 1"}),
            json.dumps({"type": "text", "text": "Fallback reply"}),
        ])
        parsed_fallback = dsh_backend.parse_dsh_stream_json(fallback_only)
        self.assertEqual(parsed_fallback["session_id"], "session-77")
        self.assertEqual(parsed_fallback["final_message"], "Fallback reply")

        err_output = "\n".join([
            json.dumps({"type": "status", "phase": "turn_end", "turn": 1, "reason": {"kind": "error", "error": {"code": "LLM_ERROR", "message": "400 invalid"}}}),
            json.dumps({"type": "final", "sessionId": "session-88", "reason": {"kind": "error", "error": {"code": "LLM_ERROR", "message": "400 invalid"}}, "text": ""}),
            json.dumps({"type": "error", "message": "Connection refused"}),
        ])
        parsed_err = dsh_backend.parse_dsh_stream_json(err_output)
        self.assertEqual(parsed_err["errors"], ["LLM_ERROR: 400 invalid", "Connection refused"])

    def test_classify_dsh_progress_line_and_no_reasoning_leak(self):
        self.assertEqual(
            dsh_backend.classify_dsh_progress_line(
                "stdout", json.dumps({"type": "session", "sessionId": "s1"})
            ),
            {"type": "progress", "message": "DeepSeek Harness session started."},
        )
        thinking_ev = dsh_backend.classify_dsh_progress_line(
            "stdout", json.dumps({"type": "thinking", "text": "SECRET_THOUGHT_TEXT"})
        )
        self.assertEqual(thinking_ev, {"type": "progress", "message": "DeepSeek Harness is thinking..."})
        self.assertNotIn("SECRET_THOUGHT_TEXT", thinking_ev["message"])
        self.assertEqual(
            dsh_backend.classify_dsh_progress_line("stdout", json.dumps({"type": "text", "text": "hello"})),
            {"type": "progress", "message": "DeepSeek Harness is generating a response..."},
        )
        self.assertEqual(
            dsh_backend.classify_dsh_progress_line(
                "stdout", json.dumps({"type": "tool_call", "tool": "bash", "callId": "c1", "input": {}})
            ),
            {"type": "progress", "message": "DeepSeek Harness is using bash."},
        )
        self.assertEqual(
            dsh_backend.classify_dsh_progress_line(
                "stdout", json.dumps({"type": "tool_result", "callId": "c1", "status": "error", "result": "fail"})
            ),
            {"type": "progress", "message": "DeepSeek Harness tool reported an error; continuing..."},
        )
        self.assertIsNone(
            dsh_backend.classify_dsh_progress_line(
                "stdout", json.dumps({"type": "tool_result", "callId": "c1", "status": "completed", "result": "ok"})
            )
        )
        self.assertEqual(
            dsh_backend.classify_dsh_progress_line(
                "stdout", json.dumps({"type": "final", "reason": {"kind": "error", "error": {"code": "E_FAIL", "message": "bad"}}, "text": ""})
            ),
            {"type": "error", "message": "E_FAIL: bad"},
        )
        self.assertEqual(
            dsh_backend.classify_dsh_progress_line("stderr", "dsh: session \"s1\" does not exist"),
            {"type": "error", "message": "dsh: session \"s1\" does not exist"},
        )
        self.assertEqual(
            dsh_backend.classify_dsh_progress_line("stderr", "Loading workspace profile..."),
            {"type": "progress", "message": "Loading workspace profile..."},
        )

    def test_local_harness_mode_dsh_variants_and_description(self):
        local_backend._cache.clear()
        self.addCleanup(local_backend._cache.clear)
        for val in ("dsh", "deepseek-harness", "deepseek_harness"):
            with mock.patch.dict(os.environ, {"KOOKAI_LOCAL_HARNESS": val}):
                self.assertEqual(qwen_backend.local_harness_mode(), "dsh")
                self.assertFalse(qwen_backend.should_use_qwen_harness())

        with mock.patch.dict(os.environ, {"KOOKAI_LOCAL_HARNESS": "dsh"}), \
             mock.patch.object(local_backend, "_request", return_value=iter([{"data": [{"id": "inkling-2-mini:latest"}]}])), \
             mock.patch.object(dsh_backend, "is_dsh_available", return_value=True):
            models = local_backend.discover_local_models(force=True)
        self.assertIn("DeepSeek Harness", models[0]["description"])


class DshIntegrationAndRoutingTests(unittest.TestCase):
    def setUp(self):
        local_backend._cache.clear()
        env_patch = mock.patch.dict(os.environ, {"KOOKAI_LOCAL_HARNESS": "dsh", "KOOKAI_LOCAL_LLM_API_KEY": ""})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        self.local_model = {
            "id": "local-inkling2",
            "label": "inkling-2-mini:latest (Local)",
            "description": "Local LLM • DeepSeek Harness • workspace tools",
            "provider": "local",
            "cli_model": "local/inkling-2-mini:latest",
            "badge": "Local",
            "usage_bucket": "local",
            "enabled": True,
            "capabilities": {"effort": [], "speed": [], "thinking": True, "thinking_required": False},
        }
        self.catalog = {
            "schema_version": 1,
            "catalog_version": "test",
            "default_model": "local-inkling2",
            "models": [self.local_model],
        }

    def test_run_local_llm_routes_to_dsh_persists_resumes_and_recovers(self):
        calls = []
        progress_events = []

        def fake_run_agent(cmd, cwd_path, **kwargs):
            patch_path = cmd[cmd.index("--patch") + 1]
            with open(patch_path, encoding="utf-8") as stream:
                patch_data = json.load(stream)
            calls.append((list(cmd), cwd_path, kwargs.get("stdin_text", ""), kwargs.get("env", {}), patch_data))
            if "--session-id" in cmd and cmd[cmd.index("--session-id") + 1] == "stale-sid":
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout=json.dumps({"type": "error", "message": 'session "stale-sid" does not exist'}),
                    stderr='dsh: session "stale-sid" does not exist',
                )
            sid = cmd[cmd.index("--session-id") + 1] if "--session-id" in cmd else "session-fresh-1"
            out = "\n".join([
                json.dumps({"type": "session", "sessionId": sid, "cwd": cwd_path}),
                json.dumps({"type": "final", "sessionId": sid, "reason": {"kind": "completed"}, "text": f"DSH reply ({sid})"}),
            ])
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = os.path.join(tmp, "MyProj")
            os.makedirs(ws_dir)
            with (
                mock.patch.object(main, "PROJECTS_ROOTS", (tmp,)),
                mock.patch.object(main, "CANONICAL_CONVERSATIONS_FILE", os.path.join(tmp, "conversations.json")),
                mock.patch.object(main, "CONVERSATION_METADATA_FILE", os.path.join(tmp, "metadata.json")),
                mock.patch.object(main, "get_workspace_alignment_context", return_value=""),
                mock.patch.object(main, "load_runtime_model_catalog", return_value=self.catalog),
                mock.patch.object(main, "should_use_dsh_harness", return_value=True),
                mock.patch.object(main, "should_use_qwen_harness", return_value=False),
                mock.patch.object(main, "resolve_dsh_executable", return_value="/Users/kai/.local/bin/dsh"),
                mock.patch.object(main, "convo_id_mapping", {}),
                mock.patch.object(main, "in_memory_chats", {}),
                mock.patch.object(main, "run_agent_command", side_effect=fake_run_agent),
            ):
                # Turn 1: fresh session via build_chat_response (Sandbox, thinking=True)
                req1 = main.ChatRequest(
                    message="Hello inkling2",
                    model="local-inkling2",
                    provider="local",
                    workspace="MyProj",
                    target="Sandbox",
                    thinking=True,
                    conversation_id="temp-local-1",
                )
                res1 = main.build_chat_response(req1)
                self.assertEqual(res1["reply"], "DSH reply (session-fresh-1)")
                self.assertEqual(res1["provider"], "local")
                self.assertEqual(res1["conversation_id"], "local_dsh_session-fresh-1")
                self.assertIn("workspace-write", calls[0][0])
                self.assertNotIn("--session-id", calls[0][0])
                self.assertEqual(calls[0][4][2]["config"]["reasoningEffort"], "low")
                record = main.get_canonical_conversation("local_dsh_session-fresh-1")
                self.assertEqual(len(record["messages"]), 2)

                # Turn 2: resume existing session (Real, thinking=False)
                req2 = main.ChatRequest(
                    message="Follow up",
                    model="local-inkling2",
                    provider="local",
                    workspace="MyProj",
                    target="Real",
                    thinking=False,
                    conversation_id="local_dsh_session-fresh-1",
                )
                res2 = main.build_chat_response(req2)
                self.assertEqual(res2["conversation_id"], "local_dsh_session-fresh-1")
                self.assertIn("danger-full-access", calls[1][0])
                self.assertEqual(calls[1][0][calls[1][0].index("--session-id") + 1], "session-fresh-1")
                self.assertEqual(calls[1][4][2]["config"]["reasoningEffort"], "off")

                # Turn 3: stale session ID recovers into fresh session with canonical history
                main.in_memory_chats["local_dsh_stale-sid"] = [
                    {"role": "user", "content": "Remember 42"},
                    {"role": "assistant", "content": "Noted 42"},
                ]
                reply3, cid3 = main.run_local_llm(
                    "What did I say?",
                    "local-inkling2",
                    "local_dsh_stale-sid",
                    "MyProj",
                    target="Real",
                    progress_callback=lambda t, m: progress_events.append((t, m)),
                )
                self.assertEqual(reply3, "DSH reply (session-fresh-1)")
                self.assertEqual(cid3, "local_dsh_session-fresh-1")
                self.assertEqual(len(calls), 4)
                self.assertIn("--session-id", calls[2][0])
                self.assertNotIn("--session-id", calls[3][0])
                self.assertIn("[Previous Conversation History]", calls[3][2])
                self.assertIn("Remember 42", calls[3][2])
                self.assertEqual(calls[3][3][dsh_backend.DSH_LOCAL_API_KEY_ENV], "local")
                self.assertTrue(any("fresh session" in msg.lower() for _, msg in progress_events))

    def test_partial_progress_is_throttled_without_hiding_errors(self):
        events = []

        def fake_run(cmd, cwd_path, **kwargs):
            classify = kwargs["progress_line_classifier"]
            line = json.dumps({"type": "thinking", "text": "not for display"})
            with mock.patch.object(main.time, "monotonic", side_effect=[0, 1, 5]):
                events.extend(classify("stdout", line) for _ in range(3))
            events.append(classify("stderr", "Error: server stopped"))
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"type": "final", "sessionId": "sid", "reason": {"kind": "completed"}, "text": "Done"}),
                stderr="",
            )

        model = dict(self.local_model, capabilities={"thinking": False})
        with (
            mock.patch.object(main, "resolve_dsh_executable", return_value="dsh"),
            mock.patch.object(main, "run_agent_command", side_effect=fake_run),
            mock.patch.object(main, "get_canonical_conversation", return_value=None),
            mock.patch.object(main, "convo_id_mapping", {}),
        ):
            reply, _ = main.run_dsh_local_cli("hello", model, "test")
        self.assertEqual(reply, "Done")
        self.assertEqual(
            events,
            [
                {"type": "progress", "message": "DeepSeek Harness is thinking..."},
                None,
                {"type": "progress", "message": "DeepSeek Harness is thinking..."},
                {"type": "error", "message": "Error: server stopped"},
            ],
        )

    def test_dsh_error_timeout_and_cancel_never_failover_to_cloud(self):
        self.assertEqual(
            main.PROVIDER_FAILOVER_ORDER,
            ["agy", "claude", "codex", "kimi", "zai", "xai", "muse", "deepseek"],
        )

        failed_proc = subprocess.CompletedProcess(["dsh"], 1, stdout="", stderr="Local server crashed")
        with (
            mock.patch.object(main, "load_runtime_model_catalog", return_value=self.catalog),
            mock.patch.object(main, "should_use_dsh_harness", return_value=True),
            mock.patch.object(main, "resolve_dsh_executable", return_value="/Users/kai/.local/bin/dsh"),
            mock.patch.object(main, "run_agent_command", return_value=failed_proc),
            mock.patch.object(main, "is_provider_available") as available,
        ):
            reply, _ = main.run_selected_cli(
                "Edit file",
                "local-inkling2",
                "conv-dsh-1",
                "Sandbox",
                "KookAI",
                provider="local",
            )
        self.assertIn("DeepSeek Harness CLI Error (Exit Code 1)", reply)
        self.assertIn("Local server crashed", reply)
        available.assert_not_called()

        with (
            mock.patch.object(main, "load_runtime_model_catalog", return_value=self.catalog),
            mock.patch.object(main, "should_use_dsh_harness", return_value=True),
            mock.patch.object(main, "resolve_dsh_executable", return_value="/Users/kai/.local/bin/dsh"),
            mock.patch.object(main, "run_agent_command", side_effect=main.AgentCommandTimeout(["dsh"], 1800, "idle")),
            mock.patch.object(main, "is_provider_available") as available,
        ):
            timeout_reply, _ = main.run_selected_cli(
                "Edit file",
                "local-inkling2",
                "conv-dsh-timeout",
                "Sandbox",
                "KookAI",
                provider="local",
            )
        self.assertIn("`dsh` CLI produced no output for 1800 seconds", timeout_reply)
        available.assert_not_called()

        cancel_event = threading.Event()
        with (
            mock.patch.object(main, "load_runtime_model_catalog", return_value=self.catalog),
            mock.patch.object(main, "should_use_dsh_harness", return_value=True),
            mock.patch.object(main, "resolve_dsh_executable", return_value="/Users/kai/.local/bin/dsh"),
            mock.patch.object(main, "run_agent_command", side_effect=main.AgentCommandCancelled("cancelled")),
            mock.patch.object(main, "is_provider_available") as available,
        ):
            with self.assertRaises(main.AgentCommandCancelled):
                main.run_selected_cli(
                    "Edit file",
                    "local-inkling2",
                    "conv-dsh-2",
                    "Sandbox",
                    "KookAI",
                    provider="local",
                    cancel_event=cancel_event,
                )
        available.assert_not_called()

    def test_cli_manager_requirements_and_endpoints_include_dsh(self):
        definition = cli_manager.CLI_DEFINITIONS["dsh"]
        self.assertEqual(definition.install_kind, "npm")
        self.assertEqual(definition.install_source, "@deepseek-ai/dsh")
        self.assertEqual(definition.executable, "dsh")
        self.assertEqual(definition.env_path, "DSH_CLI_PATH")

        req_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "requirements.txt")
        self.assertIn("dsh", cli_manager.parse_cli_requirements(req_path))

        req = SimpleNamespace(
            client=SimpleNamespace(host="127.0.0.1"),
            headers={},
            query_params={},
        )
        with mock.patch.object(
            main,
            "install_cli",
            return_value={"id": "dsh", "installed": True, "status": "installed"},
        ) as install_mock:
            res = asyncio.run(main.install_cli_requirement("dsh", req))
        self.assertEqual(res.status_code, 200)
        install_mock.assert_called_once_with("dsh")

        with (
            mock.patch.object(
                main,
                "get_cli_statuses",
                return_value=[{"id": "dsh", "installed": True, "status": "installed"}],
            ),
            mock.patch.object(
                main,
                "launch_cli_login",
                return_value={"launched": True, "message": "Opened", "command": "dsh"},
            ) as login_mock,
        ):
            res_conn = asyncio.run(main.connect_cli_account("dsh", req))
        self.assertEqual(res_conn.status_code, 200)
        login_mock.assert_called_once_with("dsh", main.APP_DIR)

    def test_dsh_patch_document_magnitude_compat_and_compaction_env(self):
        rows = dsh_backend.build_dsh_patch_document(
            "http://127.0.0.1:10100/inference/v1",
            "local:qwen4-35b-a3b-uncensored-q4_k_m:08246ba38eb5",
            thinking=True,
            env={
                "KOOKAI_DSH_CONTEXT_WINDOW": "131072",
                "KOOKAI_DSH_DEFAULT_MAX_TOKENS": "16384",
                "KOOKAI_DSH_TIMEOUT_MS": "1800000",
                "KOOKAI_DSH_CACHE_RETENTION": "long",
                "KOOKAI_DSH_RETRY_MAX_RETRIES": "3",
                "KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO": "0.58",
                "KOOKAI_DSH_COMPACTION_HEADROOM_TOKENS": "24576",
                "KOOKAI_DSH_COMPACTION_RETAIN_RATIO": "0.25",
                "KOOKAI_DSH_COMPACTION_MAX_TOKENS": "8192",
                "KOOKAI_DSH_COMPACTION_MAX_RETRIES": "3",
                "KOOKAI_DSH_TOOL_PRUNE_THRESHOLD_CHARS": "32768",
                "KOOKAI_DSH_TOOL_PRUNE_HEAD_CHARS": "16384",
                "KOOKAI_DSH_TOOL_PRUNE_TAIL_CHARS": "8192",
            },
        )
        by_id = {row["id"]: row for row in rows}
        provider = by_id["llm-pi-ai"]["config"]["providers"][dsh_backend.DSH_LOCAL_PROVIDER_ID]
        self.assertEqual(provider["compat"]["supportsDeveloperRole"], False)
        self.assertEqual(provider["compat"]["maxTokensField"], "max_tokens")
        self.assertEqual(
            provider["models"][0]["reasoningEfforts"],
            {"off": "none", "low": "low", "medium": "high", "high": "high"},
        )
        self.assertEqual(
            by_id["compaction-basic"]["config"],
            {
                "thresholdRatio": 0.58,
                "headroomTokens": 24576,
                "retainRatio": 0.25,
                "maxTokens": 8192,
                "compactionRetries": 3,
                "maxOverflowRetries": 3,
            },
        )
        self.assertEqual(
            by_id["tool-result-pruner"]["config"],
            {
                "thresholdChars": 32768,
                "headChars": 16384,
                "tailChars": 8192,
            },
        )

    def test_dsh_patch_document_llamacpp_qwen4_compat_and_efforts(self):
        env = {
            "KOOKAI_DSH_CONTEXT_WINDOW": "262144",
            "KOOKAI_DSH_DEFAULT_MAX_TOKENS": "32768",
            "KOOKAI_DSH_TIMEOUT_MS": "2400000",
            "KOOKAI_DSH_STREAM_IDLE_TIMEOUT_MS": "1800000",
            "KOOKAI_DSH_CACHE_RETENTION": "long",
            "KOOKAI_DSH_RETRY_MAX_RETRIES": "4",
            "KOOKAI_DSH_THINKING_FORMAT": "openai",
            "KOOKAI_DSH_REASONING_EFFORT": "xhigh",
            "KOOKAI_DSH_MAX_REQUEST_IMAGE_BYTES": "41943040",
            "KOOKAI_DSH_MAX_REQUEST_IMAGES": "50",
            "KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO": "0.78",
            "KOOKAI_DSH_COMPACTION_HEADROOM_TOKENS": "24576",
            "KOOKAI_DSH_COMPACTION_RETAIN_RATIO": "0.25",
            "KOOKAI_DSH_COMPACTION_MAX_TOKENS": "16384",
            "KOOKAI_DSH_COMPACTION_MAX_RETRIES": "3",
            "KOOKAI_DSH_TOOL_PRUNE_THRESHOLD_CHARS": "49152",
            "KOOKAI_DSH_TOOL_PRUNE_HEAD_CHARS": "24576",
            "KOOKAI_DSH_TOOL_PRUNE_TAIL_CHARS": "12288",
        }
        rows = dsh_backend.build_dsh_patch_document(
            "http://192.168.1.193:8080/v1",
            "Qwen4-35B-A3B-Uncensored",
            thinking=True,
            vision=True,
            env=env,
        )
        by_id = {row["id"]: row for row in rows}
        provider = by_id["llm-pi-ai"]["config"]["providers"][dsh_backend.DSH_LOCAL_PROVIDER_ID]
        self.assertEqual(provider["defaultContextWindow"], 262144)
        self.assertEqual(provider["defaultMaxTokens"], 32768)
        self.assertEqual(provider["timeoutMs"], 2400000)
        self.assertEqual(provider["streamIdleTimeoutMs"], 1800000)
        self.assertEqual(provider["cacheRetention"], "long")
        self.assertEqual(provider["maxRequestImageBytes"], 41943040)
        self.assertEqual(provider["maxRequestImages"], 50)
        self.assertEqual(provider["retryPolicy"], {"mode": "normal", "maxRetries": 4})
        self.assertEqual(
            provider["compat"],
            {
                "supportsStore": False,
                "supportsDeveloperRole": False,
                "maxTokensField": "max_tokens",
                "supportsReasoningEffort": True,
                "thinkingFormat": "openai",
            },
        )
        model_entry = provider["models"][0]
        self.assertEqual(model_entry["contextWindow"], 262144)
        self.assertNotIn("maxTokens", model_entry)
        self.assertEqual(model_entry["input"], ["text", "image"])
        self.assertEqual(
            model_entry["reasoningEfforts"],
            {"off": "none", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"},
        )
        self.assertEqual(by_id["agent-default-model"]["config"]["reasoningEffort"], "xhigh")
        self.assertEqual(
            by_id["compaction-basic"]["config"],
            {
                "thresholdRatio": 0.78,
                "headroomTokens": 24576,
                "retainRatio": 0.25,
                "maxTokens": 16384,
                "compactionRetries": 3,
                "maxOverflowRetries": 3,
            },
        )
        self.assertEqual(
            by_id["tool-result-pruner"]["config"],
            {
                "thresholdChars": 49152,
                "headChars": 24576,
                "tailChars": 12288,
            },
        )

        rows_off = dsh_backend.build_dsh_patch_document(
            "http://192.168.1.193:8080/v1",
            "Qwen4-35B-A3B-Uncensored",
            thinking=False,
            vision=True,
            env=env,
        )
        self.assertEqual(rows_off[2]["config"]["reasoningEffort"], "off")

    def test_dsh_patch_auto_clamps_compaction_headroom_for_32k_and_supports_lite_harness(self):
        # Ambient .env may configure compaction ratios for a 256K GPU server without
        # headroomTokens; a 32K local model must not inherit DSH's 65536 default headroom.
        rows = dsh_backend.build_dsh_patch_document(
            "http://127.0.0.1:8099/v1",
            "Qwen/Qwen4-35B-A3B",
            thinking=None,
            vision=True,
            env={
                "KOOKAI_DSH_CONTEXT_WINDOW": "32768",
                "KOOKAI_DSH_DEFAULT_MAX_TOKENS": "4096",
                "KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO": "0.78",
                "KOOKAI_DSH_SPILL_MAX_INLINE_TOKENS": "4096",
                "KOOKAI_DSH_LITE_HARNESS": "1",
            },
        )
        # Preserve canonical row indices 0..2 for existing patch consumers.
        self.assertEqual(rows[0]["id"], "session-title-llm")
        self.assertEqual(rows[1]["id"], "llm-pi-ai")
        self.assertEqual(rows[2]["id"], "agent-default-model")
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(by_id["compaction-basic"]["config"]["headroomTokens"], 4096)
        self.assertLess(
            by_id["compaction-basic"]["config"]["headroomTokens"],
            32768 - 4096,
        )
        self.assertEqual(by_id["spill-policy"]["config"], {"maxInlineTokens": 4096})
        for plugin_id in dsh_backend.LITE_DSH_DISABLED_PLUGIN_IDS:
            self.assertTrue(by_id[plugin_id]["disabled"])
        self.assertIn("Never output internal monologue", by_id["system-prompt"]["config"]["personaSuffix"])

    def test_max_tokens_detection_and_degenerate_repetition_classifier(self):
        loop_sentence = (
            "I'll respond with a friendly greeting and ask what they'd like to work on. "
            "I'll keep it simple and not over-engineer this."
        )
        loop_text = "The user greeted me in Thai.\n\n" + "\n\n".join([loop_sentence] * 30)
        self.assertTrue(dsh_backend.is_degenerate_repetition(loop_text))
        self.assertTrue(
            dsh_backend.is_degenerate_repetition(
                loop_text + "\n\nI'll respond with a friendly greeting and ask what"
            )
        )

        inline_loop = "Intro text. " + ("repeat this exact 40-character clause!! " * 25)
        self.assertTrue(dsh_backend.is_degenerate_repetition(inline_loop))

        valid_long_text = "\n\n".join(
            f"Section {idx}: Explanation of module_{idx}.py covering error recovery, "
            f"token budgeting, and canonical session persistence step {idx * 17}."
            for idx in range(1, 35)
        )
        self.assertFalse(dsh_backend.is_degenerate_repetition(valid_long_text))

        max_tok_stream = "\n".join(
            [
                json.dumps({"type": "session", "sessionId": "session-mt-1"}),
                json.dumps({"type": "status", "phase": "turn_end", "turn": 2, "reason": {"kind": "max-tokens"}}),
                json.dumps({"type": "final", "sessionId": "session-mt-1", "reason": {"kind": "max-tokens"}, "text": loop_text}),
            ]
        )
        parsed_mt = dsh_backend.parse_dsh_stream_json(max_tok_stream)
        self.assertEqual(parsed_mt["stop_reason"], "max-tokens")
        self.assertTrue(dsh_backend.is_dsh_max_tokens_result(parsed_mt))
        self.assertFalse(
            dsh_backend.is_dsh_max_tokens_result(
                {"stop_reason": "error", "errors": ["LLM_ERROR: 500"]},
                "dsh: LLM_ERROR: 500",
            )
        )
        progress_ev = dsh_backend.classify_dsh_progress_line(
            "stdout",
            json.dumps({"type": "final", "reason": {"kind": "max-tokens"}, "text": "partial"}),
        )
        self.assertEqual(progress_ev["type"], "progress")

    def test_dsh_patch_session_affinity_header_thinking_override_and_dgx_isolation(self):
        import dgx1214_backend

        rows = dsh_backend.build_dsh_patch_document(
            "http://192.168.1.193:8082/v1",
            "Qwen4-35B-A3B",
            thinking=True,
            vision=True,
            env={"KOOKAI_LOCAL_THINKING": "0", "KOOKAI_DSH_LITE_HARNESS": "1"},
            session_id="session-affinity-99\r\n",
        )
        by_id = {row["id"]: row for row in rows}
        provider = by_id["llm-pi-ai"]["config"]["providers"][dsh_backend.DSH_LOCAL_PROVIDER_ID]
        self.assertEqual(provider["headers"], {"X-Session-Id": "session-affinity-99"})
        # KOOKAI_LOCAL_THINKING=0 forces reasoningEffort="off" instead of omitting it.
        self.assertEqual(by_id["agent-default-model"]["config"]["reasoningEffort"], "off")

        # Ambient KOOKAI_DSH_LITE_HARNESS=1 tuned for Qwen4 must NOT leak into DGX 1214.
        dgx_merged = dgx1214_backend.dsh_env({"KOOKAI_DSH_LITE_HARNESS": "1"})
        self.assertEqual(dgx_merged["KOOKAI_DSH_LITE_HARNESS"], "0")
        dgx_rows = dsh_backend.build_dsh_patch_document(
            "http://127.0.0.1:59000/v1",
            "DeepSeek-V4.1-Flash-1214-Uncensored",
            thinking=True,
            vision=True,
            env=dgx_merged,
        )
        dgx_ids = {row["id"] for row in dgx_rows}
        self.assertNotIn("tool-subagent", dgx_ids)

    def test_windows_direct_node_launcher_and_compile_cache_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            shim = os.path.join(tmp, "dsh.cmd")
            with open(shim, "w", encoding="utf-8") as fh:
                fh.write("@echo off\n")
            bin_dir = os.path.join(tmp, "node_modules", "@deepseek-ai", "dsh", "lib")
            os.makedirs(bin_dir, exist_ok=True)
            bin_js = os.path.join(bin_dir, "bin.js")
            with open(bin_js, "w", encoding="utf-8") as fh:
                fh.write("// dsh bin\n")
            fake_node = os.path.join(tmp, "node.exe")
            with open(fake_node, "w", encoding="utf-8") as fh:
                fh.write("MZ")

            with mock.patch.object(dsh_backend.os, "name", "nt"):
                cmd_direct = dsh_backend.build_dsh_command(shim, "/tmp/patch.yml", target="Real")
                self.assertEqual(cmd_direct[0], os.path.abspath(fake_node))
                self.assertEqual(cmd_direct[1], os.path.realpath(bin_js))
                self.assertNotIn("cmd.exe", cmd_direct)

                # Custom/mock .cmd without @deepseek-ai/dsh falls back to cmd.exe
                bare_shim = os.path.join(tmp, "custom.cmd")
                with open(bare_shim, "w", encoding="utf-8") as fh:
                    fh.write("@echo off\n")
                os.unlink(bin_js)
                cmd_fallback = dsh_backend.build_dsh_command(
                    bare_shim, "/tmp/patch.yml", target="Sandbox"
                )
                self.assertEqual(cmd_fallback[:4], ["cmd.exe", "/d", "/s", "/c"])

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NODE_COMPILE_CACHE", None)
            os.environ.pop("DSH_TELEMETRY_DISABLED", None)
            env = dsh_backend.build_dsh_environment("http://127.0.0.1:8082/v1", "Qwen4-35B-A3B")
            self.assertEqual(env["DSH_TELEMETRY_DISABLED"], "1")
            self.assertTrue(env.get("NODE_COMPILE_CACHE"))


if __name__ == "__main__":
    unittest.main()
