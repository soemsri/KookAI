"""Tests for startup performance optimizations in main.py."""

import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import httpx

import main
from model_catalog import load_model_catalog, save_model_catalog


class StartupPerformanceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cli_dir = os.path.join(self.temp_dir.name, "cli_dir")
        self.brain_dir = os.path.join(self.cli_dir, "brain")
        os.makedirs(self.brain_dir, exist_ok=True)
        self.canonical_file = os.path.join(self.temp_dir.name, "conversations.json")
        self.meta_file = os.path.join(self.temp_dir.name, "conversation_metadata.json")

        with open(self.canonical_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "canon_1": {
                        "id": "canon_1",
                        "title": "Canonical chat",
                        "project": "KookAI",
                        "provider": "agy",
                        "model": "Gemini 4 Argon (High)",
                        "timestamp": 1700000000.0,
                        "messages": [
                            {"role": "user", "content": "Hello"},
                            {"role": "assistant", "content": "Hi there"},
                        ],
                    }
                },
                f,
            )

        self._write_brain_convo(
            "user_convo_1",
            [
                {
                    "type": "USER_INPUT",
                    "content": (
                        "<USER_REQUEST>\n"
                        "Selected KookAI project/workspace: KookAI\n"
                        "Workspace directory: D:\\Gemini\\Project\\KookAI\n\n"
                        "User message:\nFix slow workspace startup\n"
                        "</USER_REQUEST>"
                    ),
                },
                {"type": "PLANNER_RESPONSE", "content": "Investigating now."},
            ],
        )
        self._write_brain_convo(
            "subagent_run_1",
            [
                {"type": "USER_INPUT", "content": "<USER_REQUEST>\nInternal subagent task\n</USER_REQUEST>"},
                {"type": "PLANNER_RESPONSE", "content": "Done."},
            ],
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_brain_convo(self, cid: str, steps: list[dict], *, extra_log_text: str | None = None):
        logs_dir = os.path.join(self.brain_dir, cid, ".system_generated", "logs")
        os.makedirs(logs_dir, exist_ok=True)
        tp = os.path.join(logs_dir, "transcript_full.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            for step in steps:
                f.write(json.dumps(step) + "\n")
        if extra_log_text is not None:
            tasks_dir = os.path.join(self.brain_dir, cid, ".system_generated", "tasks")
            os.makedirs(tasks_dir, exist_ok=True)
            with open(os.path.join(tasks_dir, "run.log"), "w", encoding="utf-8") as f:
                f.write(extra_log_text)
        return tp

    def test_all_antigravity_cli_dirs_are_deduplicated(self):
        normalized = [os.path.normcase(os.path.abspath(p)) for p in main.ALL_ANTIGRAVITY_CLI_DIRS]
        self.assertEqual(len(normalized), len(set(normalized)))

    def test_real_conversations_summary_cache_skips_subagents_and_invalidates_on_change(self):
        with (
            mock.patch.object(main, "ALL_ANTIGRAVITY_CLI_DIRS", [self.cli_dir, self.cli_dir]),
            mock.patch.object(main, "CONVERSATION_METADATA_FILE", self.meta_file),
            mock.patch.object(main, "_real_convo_summary_cache", {}),
            mock.patch.object(
                main,
                "infer_project_from_conversation_artifacts",
                wraps=main.infer_project_from_conversation_artifacts,
            ) as infer_mock,
            mock.patch.object(
                main,
                "_extract_user_prompt_and_project",
                wraps=main._extract_user_prompt_and_project,
            ) as extract_mock,
        ):
            first = main.get_real_conversations()
            self.assertEqual([c["id"] for c in first], ["user_convo_1"])
            self.assertNotIn("messages", first[0])
            self.assertEqual(first[0]["project"], "KookAI")
            self.assertEqual(first[0]["title"], "Fix slow workspace startup")
            # Subagent run must not trigger artifact scanning, and user_convo_1 already has transcript_project
            infer_mock.assert_not_called()
            first_extract_calls = extract_mock.call_count
            self.assertGreaterEqual(first_extract_calls, 1)

            # Second call with unchanged mtime/size hits summary cache (no transcript re-parse)
            second = main.get_real_conversations()
            self.assertEqual([c["id"] for c in second], ["user_convo_1"])
            self.assertEqual(extract_mock.call_count, first_extract_calls)

            # Mutating transcript file size/mtime invalidates cache entry
            tp = os.path.join(self.brain_dir, "user_convo_1", ".system_generated", "logs", "transcript_full.jsonl")
            time.sleep(0.02)
            with open(tp, "a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "Updated reply"}) + "\n")
            third = main.get_real_conversations()
            self.assertEqual([c["id"] for c in third], ["user_convo_1"])
            self.assertGreater(extract_mock.call_count, first_extract_calls)

    async def test_list_endpoints_omit_messages_and_detail_endpoint_avoids_full_scan(self):
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app, client=("127.0.0.1", 1234)),
            base_url="http://kookai.test",
        )
        try:
            with (
                mock.patch.object(main, "ALL_ANTIGRAVITY_CLI_DIRS", [self.cli_dir]),
                mock.patch.object(main, "CANONICAL_CONVERSATIONS_FILE", self.canonical_file),
                mock.patch.object(main, "CONVERSATION_METADATA_FILE", self.meta_file),
                mock.patch.object(main, "SEED_CONVERSATIONS", []),
                mock.patch.object(main, "_real_convo_summary_cache", {}),
                mock.patch.dict(main.in_memory_chats, {}, clear=True),
                mock.patch.object(main, "get_codex_conversations", return_value=[]),
                mock.patch.object(main, "get_claude_conversations", return_value=[]),
                mock.patch.object(main, "get_kimi_conversations", return_value=[]),
                mock.patch.object(main, "get_grok_conversations", return_value=[]),
                mock.patch.object(main, "get_muse_conversations", return_value=[]),
                mock.patch.object(main, "get_deepseek_conversations", return_value=[]),
                mock.patch.object(main, "get_zai_conversations", return_value=[]),
            ):
                hist_resp = await client.get("/api/chat-history")
                self.assertEqual(hist_resp.status_code, 200)
                hist_convos = hist_resp.json()["conversations"]
                self.assertEqual({c["id"] for c in hist_convos}, {"canon_1", "user_convo_1"})
                for convo in hist_convos:
                    self.assertNotIn("messages", convo)
                    self.assertIn("title", convo)
                    self.assertIn("project", convo)
                    self.assertIn("provider", convo)
                    self.assertIn("timestamp", convo)

                convo_resp = await client.get("/api/conversations?project=KookAI")
                self.assertEqual(convo_resp.status_code, 200)
                convo_list = convo_resp.json()["conversations"]
                self.assertEqual({c["id"] for c in convo_list}, {"canon_1", "user_convo_1"})
                for convo in convo_list:
                    self.assertNotIn("messages", convo)

                with mock.patch.object(
                    main,
                    "get_real_conversations",
                    side_effect=AssertionError("get_real_conversations must not be called on detail fetch"),
                ):
                    detail_resp = await client.get("/api/conversation/user_convo_1")
                self.assertEqual(detail_resp.status_code, 200)
                detail = detail_resp.json()
                self.assertEqual(detail["project"], "KookAI")
                self.assertEqual(
                    detail["messages"],
                    [
                        {"role": "user", "content": "Fix slow workspace startup"},
                        {"role": "assistant", "content": "Investigating now."},
                    ],
                )
        finally:
            await client.aclose()

    async def test_models_wait_for_sync_false_returns_immediately_while_keeping_background_sync(self):
        model_path = os.path.join(self.temp_dir.name, "models.json")
        catalog = load_model_catalog(main.BUILTIN_MODEL_CATALOG_PATH)
        save_model_catalog(model_path, catalog)
        release = threading.Event()

        def slow_sync(path, *, force=False):
            release.wait(timeout=2)
            return load_model_catalog(path), False

        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app, client=("127.0.0.1", 1234)),
            base_url="http://kookai.test",
        )
        try:
            with (
                mock.patch.object(main, "MODEL_CATALOG_PATH", model_path),
                mock.patch.object(main, "_model_catalog_sync_task", None),
                mock.patch.object(main, "_model_catalog_sync_path", None),
                mock.patch.object(main, "_last_models_sync_check_time", 0),
                mock.patch.object(main, "sync_model_catalog", side_effect=slow_sync),
            ):
                t0 = time.perf_counter()
                resp = await client.get("/api/models?wait_for_sync=false")
                elapsed = time.perf_counter() - t0
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers["X-KookAI-Model-Sync"], "pending")
                self.assertLess(elapsed, 0.5)
                self.assertIsNotNone(main._model_catalog_sync_task)
                self.assertFalse(main._model_catalog_sync_task.done())
                release.set()
                await main._model_catalog_sync_task
        finally:
            release.set()
            await client.aclose()
