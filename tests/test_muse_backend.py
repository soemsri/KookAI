import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock

import codex_backend
import muse_backend
import main


class MuseBackendTests(unittest.TestCase):
    def test_model_provider_alias_and_effort_mapping(self):
        self.assertEqual(muse_backend.muse_model_slug("Muse Spark 1.2"), "muse-spark-1.2")
        self.assertEqual(codex_backend.resolve_provider(None, "Muse Spark 1.2"), "muse")
        self.assertEqual(
            muse_backend.normalize_muse_effort("High", "Muse Spark 1.2"),
            ("High", "high"),
        )
        with self.assertRaises(ValueError):
            codex_backend.resolve_provider("agy", "Muse Spark 1.2")

    def test_build_new_sandbox_and_resumed_real_commands(self):
        sandbox_command = muse_backend.build_muse_command(
            "muse",
            "Explain this project",
            "Muse Spark 1.2",
            effort="Low",
            target="Sandbox",
            cwd_path="/workspace/project",
        )
        self.assertEqual(sandbox_command[0], "muse")
        self.assertIn("muse-spark-1.2", sandbox_command)
        self.assertIn("streaming-json", sandbox_command)
        self.assertIn("--no-auto-update", sandbox_command)
        self.assertIn("--always-approve", sandbox_command)
        self.assertIn("--sandbox", sandbox_command)
        self.assertIn("workspace", sandbox_command)
        self.assertIn("--cwd", sandbox_command)
        self.assertIn("low", sandbox_command)
        self.assertNotIn("--resume", sandbox_command)

        resumed_command = muse_backend.build_muse_command(
            "muse",
            "Continue",
            "Muse Spark 1.2",
            target="Real",
            conversation_id="muse_session-123",
        )
        self.assertIn("--resume", resumed_command)
        self.assertIn("session-123", resumed_command)
        self.assertNotIn("--sandbox", resumed_command)

    def test_parse_streaming_json_collects_chunks_session_and_errors(self):
        output = "\n".join(
            [
                json.dumps({"type": "thought", "data": "Checking files"}),
                json.dumps({"type": "text", "data": "Hello"}),
                json.dumps({"type": "text", "data": " world"}),
                json.dumps(
                    {
                        "type": "end",
                        "stopReason": "EndTurn",
                        "sessionId": "session-123",
                    }
                ),
            ]
        )

        parsed = muse_backend.parse_muse_streaming_json(output)

        self.assertEqual(parsed["session_id"], "session-123")
        self.assertEqual(parsed["final_message"], "Hello world")
        self.assertEqual(parsed["stop_reason"], "EndTurn")
        self.assertEqual(parsed["errors"], [])

        error = muse_backend.parse_muse_streaming_json(
            json.dumps({"type": "error", "message": "Not signed in"})
        )
        self.assertEqual(error["errors"], ["Not signed in"])

    def test_selected_cli_routes_to_muse(self):
        with mock.patch.object(
            main,
            "run_muse_cli",
            return_value=("done", "muse_session-1"),
        ) as run_muse:
            result = main.run_selected_cli(
                "hello",
                "Muse Spark 1.2",
                "temp-1",
                "Sandbox",
                "agy",
                provider="muse",
            )

        self.assertEqual(result, ("done", "muse_session-1"))
        run_muse.assert_called_once()

    def test_muse_history_is_persisted_and_loaded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_path = os.path.join(temp_dir, "muse_conversations.json")
            with mock.patch.object(main, "MUSE_CONVERSATIONS_FILE", history_path):
                main.persist_muse_exchange(
                    "muse_session-1",
                    "agy",
                    "Muse Spark 1.2",
                    "Medium",
                    "hello",
                    "hi",
                )
                record = main.get_muse_conversation("muse_session-1")

        self.assertEqual(record["provider"], "muse")
        self.assertEqual(record["session_id"], "session-1")
        self.assertEqual(record["effort"], "Medium")
        self.assertEqual(len(record["messages"]), 2)

    def test_parse_streaming_json_flags_meta_api_402_error_and_drops_placeholder_session(self):
        err_text = (
            "[Meta API Error 402]: Billing verification failed. Billing Issue. "
            "To use this API key, your team needs to resolve a billing issue first."
        )
        output = "\n".join(
            [
                json.dumps({"type": "text", "data": err_text}),
                json.dumps(
                    {
                        "type": "end",
                        "sessionId": "muse_session_123",
                        "stopReason": "error",
                    }
                ),
            ]
        )

        parsed = muse_backend.parse_muse_streaming_json(output)

        self.assertIsNone(parsed["session_id"])
        self.assertEqual(parsed["final_message"], "")
        self.assertEqual(parsed["stop_reason"], "error")
        self.assertTrue(any("[Meta API Error 402]" in item for item in parsed["errors"]))

        classified = muse_backend.classify_muse_progress_line(
            "stdout",
            json.dumps({"type": "text", "data": err_text}),
        )
        self.assertEqual(classified, {"type": "error", "message": err_text})

    def test_parse_streaming_json_flags_unconfigured_billing_stub(self):
        stub_reply = (
            'Hello! I am Meta Muse Spark 1.2.\n\nI received your request: "hi"\n\n'
            "Status: No key | Model: muse-spark-1.2\n"
            "Note: To enable cloud completions, please add a billing payment method at https://dev.meta.ai/billing"
        )
        output = "\n".join(
            [
                json.dumps({"type": "text", "data": stub_reply}),
                json.dumps(
                    {
                        "type": "end",
                        "sessionId": "muse_session_123",
                        "stopReason": "stop",
                    }
                ),
            ]
        )
        parsed = muse_backend.parse_muse_streaming_json(output)
        self.assertIsNone(parsed["session_id"])
        self.assertEqual(parsed["final_message"], "")
        self.assertTrue(parsed["errors"])

    def test_run_muse_cli_preserves_original_cid_and_returns_cli_error_on_402(self):
        err_text = "[Meta API Error 402]: Billing verification failed."
        stdout = "\n".join(
            [
                json.dumps({"type": "text", "data": err_text}),
                json.dumps(
                    {
                        "type": "end",
                        "sessionId": "muse_session_123",
                        "stopReason": "error",
                    }
                ),
            ]
        )
        original_cid = "6628f9e7-eebd-4551-bb53-ffc98345b199"
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            mock.patch.object(main, "resolve_muse_executable", return_value="/bin/muse"),
            mock.patch.object(main, "resolve_project_directory", return_value=temp_dir),
            mock.patch.object(
                main,
                "run_agent_command",
                return_value=subprocess.CompletedProcess(
                    args=["muse"],
                    returncode=0,
                    stdout=stdout,
                    stderr="",
                ),
            ),
            mock.patch.dict(main.convo_id_mapping, {}, clear=True),
        ):
            reply, resolved_cid = main.run_muse_cli(
                message="ฉากสนามหลวงเอาธงชาติไทยกับธงสีฟ้าออก",
                model_ui_name="Muse Spark 1.2",
                conversation_id=original_cid,
                target="Real",
                workspace="TornRacing",
            )
            self.assertEqual(resolved_cid, original_cid)
            self.assertNotIn(f"muse:TornRacing:{original_cid}", main.convo_id_mapping)
            self.assertTrue(main.is_execution_failure(reply))
            self.assertIn("Muse CLI Error", reply)
            self.assertIn("[Meta API Error 402]", reply)


if __name__ == "__main__":
    unittest.main()
