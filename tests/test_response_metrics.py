import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import claude_backend
import codex_backend
import deepseek_backend
import dsh_backend
import grok_backend
import kimi_backend
import local_backend
import main
import muse_backend
import qwen_backend
import response_metrics
import zai_backend


class ResponseMetricsUnitTests(unittest.TestCase):
    def test_build_and_normalize_require_real_positive_tokens_and_speed(self):
        m = response_metrics.build_response_metrics(
            output_tokens=250,
            duration_s=5.0,
            input_tokens=1024,
            total_duration_s=5.4,
        )
        self.assertEqual(
            m,
            {
                "tok_per_sec": 50.0,
                "output_tokens": 250,
                "duration_ms": 5400,
                "input_tokens": 1024,
            },
        )
        self.assertEqual(response_metrics.normalize_response_metrics(m), m)

        # Explicit engine tok/s wins over wall duration
        engine_m = response_metrics.build_response_metrics(
            output_tokens=40,
            tok_per_sec=25.59,
            total_duration_s=2.1,
        )
        self.assertEqual(engine_m["tok_per_sec"], 25.6)
        self.assertEqual(engine_m["output_tokens"], 40)
        self.assertEqual(engine_m["duration_ms"], 2100)

        # Missing, zero, boolean, negative, or unmeasurable timing must return None (badge hidden)
        for bad_kwargs in (
            {"output_tokens": None, "duration_s": 1.0},
            {"output_tokens": 0, "duration_s": 1.0},
            {"output_tokens": -10, "duration_s": 1.0},
            {"output_tokens": True, "duration_s": 1.0},
            {"output_tokens": 12.5, "duration_s": 1.0},
            {"output_tokens": 100, "duration_s": 0.0},
            {"output_tokens": 100, "duration_s": 0.001},
            {"output_tokens": 100, "duration_s": None, "tok_per_sec": None},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                self.assertIsNone(response_metrics.build_response_metrics(**bad_kwargs))

        # Estimated payloads must always be rejected
        self.assertIsNone(
            response_metrics.normalize_response_metrics(
                {"tok_per_sec": 30.0, "output_tokens": 100, "is_estimated": True}
            )
        )
        self.assertIsNone(
            response_metrics.normalize_response_metrics(
                {"tok_per_sec": 30.0, "output_tokens": 100, "estimated": True}
            )
        )

    def test_cli_parsers_extract_real_usage_and_return_none_when_absent(self):
        # 1. DSH accumulates step_end camelCase outputTokens across steps
        dsh_out = "\n".join([
            json.dumps({"type": "session", "sessionId": "s-1"}),
            json.dumps({"type": "status", "phase": "step_end", "turn": 1, "step": 1, "usage": {"inputTokens": 500, "outputTokens": 45}}),
            json.dumps({"type": "status", "phase": "step_end", "turn": 1, "step": 2, "usage": {"inputTokens": 620, "outputTokens": 155}}),
            json.dumps({"type": "final", "sessionId": "s-1", "reason": {"kind": "completed"}, "text": "Done"}),
        ])
        dsh_parsed = dsh_backend.parse_dsh_stream_json(dsh_out)
        self.assertEqual(dsh_parsed["usage"], {"output_tokens": 200, "input_tokens": 1120})
        self.assertIsNone(
            dsh_backend.parse_dsh_stream_json(json.dumps({"type": "final", "text": "No usage"}))["usage"]
        )

        # 2. Claude & Qwen capture result usage + duration_api_ms
        claude_out = json.dumps({
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "session_id": "c-1",
            "result": "Hello",
            "duration_ms": 4500,
            "duration_api_ms": 2000,
            "usage": {"input_tokens": 300, "output_tokens": 120},
        })
        c_parsed = claude_backend.parse_claude_stream_json(claude_out)
        self.assertEqual(
            c_parsed["usage"],
            {"output_tokens": 120, "input_tokens": 300, "duration_api_ms": 2000.0, "duration_ms": 4500.0},
        )
        q_parsed = qwen_backend.parse_qwen_stream_json(claude_out)
        self.assertEqual(q_parsed["usage"]["output_tokens"], 120)
        self.assertEqual(q_parsed["usage"]["duration_api_ms"], 2000.0)

        # 3. Codex turn.completed usage
        codex_out = "\n".join([
            json.dumps({"type": "thread.started", "thread_id": "t-1"}),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "Hi"}}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 900, "output_tokens": 75}}),
        ])
        self.assertEqual(
            codex_backend.parse_codex_jsonl(codex_out)["usage"],
            {"output_tokens": 75, "input_tokens": 900},
        )
        self.assertIsNone(
            codex_backend.parse_codex_jsonl(json.dumps({"type": "turn.completed", "usage": {}}))["usage"]
        )

        # 4. Z.ai (OpenCode) step_finish part.tokens
        zai_out = "\n".join([
            json.dumps({"type": "text", "sessionID": "z-1", "part": {"type": "text", "text": "Hi"}}),
            json.dumps({"type": "step_finish", "sessionID": "z-1", "part": {"type": "step-finish", "tokens": {"input": 410, "output": 88}}}),
        ])
        self.assertEqual(
            zai_backend.parse_zai_stream_json(zai_out)["usage"],
            {"output_tokens": 88, "input_tokens": 410},
        )

        # 5. DeepSeek, Kimi, Grok, Muse usage extraction
        ds_out = "\n".join([
            json.dumps({"role": "assistant", "content": "ok", "usage": {"prompt_tokens": 50, "completion_tokens": 25}}),
        ])
        self.assertEqual(
            deepseek_backend.parse_deepseek_stream_json(ds_out)["usage"],
            {"output_tokens": 25, "input_tokens": 50},
        )
        self.assertEqual(
            kimi_backend.parse_kimi_stream_json(ds_out)["usage"],
            {"output_tokens": 25, "input_tokens": 50},
        )
        gm_out = "\n".join([
            json.dumps({"type": "text", "data": "ok"}),
            json.dumps({"type": "end", "sessionId": "g-1", "stopReason": "EndTurn", "usage": {"input_tokens": 40, "output_tokens": 20}}),
        ])
        self.assertEqual(
            grok_backend.parse_grok_streaming_json(gm_out)["usage"],
            {"output_tokens": 20, "input_tokens": 40},
        )
        self.assertEqual(
            muse_backend.parse_muse_streaming_json(gm_out)["usage"],
            {"output_tokens": 20, "input_tokens": 40},
        )

    def test_complete_local_captures_engine_timings_or_hides_when_absent_and_falls_back_stream_options(self):
        mode = {"kind": "veltra_timings", "calls": []}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                mode["calls"].append(body)
                if mode["kind"] == "reject_stream_options" and "stream_options" in body:
                    err = json.dumps({"error": {"message": "Unknown parameter: stream_options"}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\n')
                self.wfile.write(b'data: {"choices":[{"delta":{"content":" there"},"finish_reason":"stop"}]}\n\n')
                if mode["kind"] == "veltra_timings":
                    self.wfile.write(
                        b'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":16},'
                        b'"timings":{"tokens_per_second":32.46,"decode_s":0.4929}}\n\n'
                    )
                self.wfile.write(b"data: [DONE]\n\n")

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        model = {"cli_model": "local/test", "capabilities": {"thinking": False}}
        try:
            # 1. Veltra / llama.cpp engine timings + choices:[] usage chunk
            metrics_out = {}
            reply = local_backend.complete_local(
                model, [{"role": "user", "content": "hi"}], base_url=base, api_key="", metrics_out=metrics_out
            )
            self.assertEqual(reply, "Hello there")
            self.assertEqual(mode["calls"][-1]["stream_options"], {"include_usage": True})
            self.assertEqual(metrics_out["tok_per_sec"], 32.5)
            self.assertEqual(metrics_out["output_tokens"], 16)
            self.assertEqual(metrics_out["input_tokens"], 20)
            self.assertEqual(local_backend.get_last_local_metrics(), metrics_out)

            # 2. Server that rejects stream_options seamlessly retries without it and reports None metrics
            mode["kind"] = "reject_stream_options"
            mode["calls"].clear()
            metrics_out_none = {}
            reply2 = local_backend.complete_local(
                model, [{"role": "user", "content": "hi"}], base_url=base, api_key="", metrics_out=metrics_out_none
            )
            self.assertEqual(reply2, "Hello there")
            self.assertEqual(len(mode["calls"]), 2)
            self.assertIn("stream_options", mode["calls"][0])
            self.assertNotIn("stream_options", mode["calls"][1])
            self.assertEqual(metrics_out_none, {})
            self.assertIsNone(local_backend.get_last_local_metrics())
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

    def test_agy_transcript_metrics_extracts_real_tokens_and_subtracts_tool_wait(self):
        now_epoch = time.time()
        iso = lambda ts: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))
        cid = "agy-metrics-test-cid"
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = os.path.join(tmp, "brain", cid, ".system_generated", "logs")
            os.makedirs(logs_dir)
            tpath = os.path.join(logs_dir, "transcript.jsonl")
            entries = [
                {"step_index": 0, "type": "USER_INPUT", "created_at": iso(now_epoch)},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "created_at": iso(now_epoch + 2), "input_tokens": 1000, "output_tokens": 80},
                {"step_index": 2, "type": "GENERIC", "created_at": iso(now_epoch + 6)},  # 4s tool wait
                {"step_index": 3, "type": "PLANNER_RESPONSE", "created_at": iso(now_epoch + 8), "input_tokens": 1200, "output_tokens": 120, "content": "Final answer"},
            ]
            with open(tpath, "w", encoding="utf-8") as fh:
                for row in entries:
                    fh.write(json.dumps(row) + "\n")

            with mock.patch.object(main, "ALL_ANTIGRAVITY_CLI_DIRS", [tmp]):
                # Total wall = 8.0s, tool wait = 4.0s -> LLM duration = 4.0s, output_tokens = 200 -> 50.0 tok/s
                m = main._extract_latest_agy_turn_metrics(cid, now_epoch - 1.0, 8.0)
            self.assertEqual(m["output_tokens"], 200)
            self.assertEqual(m["input_tokens"], 2200)
            self.assertEqual(m["tok_per_sec"], 50.0)
            self.assertEqual(m["duration_ms"], 8000)

    def test_end_to_end_persistence_reload_and_failover_isolation(self):
        claude_catalog = {
            "schema_version": 1,
            "catalog_version": "test",
            "default_model": "Claude Sonnet 5.5 (Medium)",
            "models": [
                {
                    "id": "Claude Sonnet 5.5 (Medium)",
                    "label": "Claude Sonnet 5.5 (Medium)",
                    "provider": "claude",
                    "cli_model": "claude-sonnet-5-5",
                    "enabled": True,
                    "capabilities": {"effort": ["Low", "Medium", "High"], "speed": [], "thinking": True, "thinking_required": False},
                },
                {
                    "id": "Gemini 4 Argon (High)",
                    "label": "Gemini 4 Argon (High)",
                    "provider": "agy",
                    "cli_model": "gemini-4-argon-high",
                    "enabled": True,
                    "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
                },
            ],
        }

        def fake_claude_run(cmd, cwd_path, **kwargs):
            out = json.dumps({
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "session_id": "sess-metrics-1",
                "result": "Claude answer with real usage",
                "duration_ms": 2500,
                "duration_api_ms": 2000,
                "usage": {"input_tokens": 400, "output_tokens": 90},
            })
            if kwargs.get("raw_line_callback"):
                kwargs["raw_line_callback"]("stdout", out)
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = os.path.join(tmp, "KookAI")
            os.makedirs(ws_dir)
            claude_hist = os.path.join(tmp, "claude_conversations.json")
            canonical_hist = os.path.join(tmp, "conversations.json")
            meta_file = os.path.join(tmp, "metadata.json")

            with (
                mock.patch.object(main, "PROJECTS_ROOTS", (tmp,)),
                mock.patch.object(main, "CLAUDE_CONVERSATIONS_FILE", claude_hist),
                mock.patch.object(main, "CANONICAL_CONVERSATIONS_FILE", canonical_hist),
                mock.patch.object(main, "CONVERSATION_METADATA_FILE", meta_file),
                mock.patch.object(main, "get_workspace_alignment_context", return_value=""),
                mock.patch.object(main, "load_runtime_model_catalog", return_value=claude_catalog),
                mock.patch.object(main, "resolve_claude_executable", return_value="/bin/claude"),
                mock.patch.object(main, "run_agent_command", side_effect=fake_claude_run),
                mock.patch.object(main, "in_memory_chats", {}),
                mock.patch.object(main, "convo_id_mapping", {}),
            ):
                req = main.ChatRequest(
                    message="Explain tok/s",
                    model="Claude Sonnet 5.5 (Medium)",
                    provider="claude",
                    workspace="KookAI",
                    target="Sandbox",
                    conversation_id="temp_metrics_1",
                )
                res = main.build_chat_response(req)
                self.assertEqual(res["reply"], "Claude answer with real usage")
                self.assertEqual(
                    res["metrics"],
                    {"tok_per_sec": 45.0, "output_tokens": 90, "duration_ms": 2500, "input_tokens": 400},
                )

                # Clear memory cache and verify /api/conversation/{cid} loader restores persisted metrics
                cid = res["conversation_id"]
                main.in_memory_chats.clear()
                loaded = main._load_conversation_details_sync(cid, token=None)
                self.assertEqual(len(loaded["messages"]), 2)
                self.assertNotIn("metrics", loaded["messages"][0])
                self.assertEqual(
                    loaded["messages"][1]["metrics"],
                    {"tok_per_sec": 45.0, "output_tokens": 90, "duration_ms": 2500, "input_tokens": 400},
                )

                # Verify failed primary provider metrics NEVER leak onto fallback provider without real tokens
                def failing_primary(*args, **kwargs):
                    main.record_turn_metrics({"tok_per_sec": 99.9, "output_tokens": 999, "duration_ms": 1000})
                    return ("⚠️ **Claude CLI Error (Exit Code 1)**\n\n```\nboom\n```", "claude_fail")

                def plain_fallback(*args, **kwargs):
                    return ("Fallback reply without token count", "agy_fb_1")

                with (
                    mock.patch.object(main, "run_claude_cli", side_effect=failing_primary),
                    mock.patch.object(main, "is_provider_available", side_effect=lambda p: p == "agy"),
                    mock.patch.object(main, "run_agy_cli", side_effect=plain_fallback),
                ):
                    fb_res = main.build_chat_response(
                        main.ChatRequest(
                            message="Trigger failover",
                            model="Claude Sonnet 5.5 (Medium)",
                            provider="claude",
                            workspace="KookAI",
                            target="Sandbox",
                            conversation_id="temp_fb_1",
                        )
                    )
                self.assertIn("Automatic Failover", fb_res["reply"])
                self.assertIsNone(fb_res["metrics"])
                self.assertNotIn("metrics", main.in_memory_chats["agy_fb_1"][-1])


if __name__ == "__main__":
    unittest.main()
