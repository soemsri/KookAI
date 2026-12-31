import asyncio
import os
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException

import cli_manager
import main


def completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(
        args=[],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


class AgentCommandTimeoutTests(unittest.TestCase):
    def test_active_command_can_run_longer_than_idle_timeout(self):
        script = (
            "import time\n"
            "for index in range(8):\n"
            "    print(index, flush=True)\n"
            "    time.sleep(0.04)\n"
        )
        result = main.run_agent_command(
            [sys.executable, "-u", "-c", script],
            os.getcwd(),
            timeout=0.12,
            max_runtime=0,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("7", result.stdout)

    def test_silent_command_hits_idle_timeout(self):
        with self.assertRaises(main.AgentCommandTimeout) as context:
            main.run_agent_command(
                [sys.executable, "-c", "import time; time.sleep(1)"],
                os.getcwd(),
                timeout=0.05,
                max_runtime=0,
            )
        self.assertEqual(context.exception.reason, "idle")

    def test_optional_max_runtime_stops_active_command(self):
        script = (
            "import time\n"
            "while True:\n"
            "    print('working', flush=True)\n"
            "    time.sleep(0.02)\n"
        )
        with self.assertRaises(main.AgentCommandTimeout) as context:
            main.run_agent_command(
                [sys.executable, "-u", "-c", script],
                os.getcwd(),
                timeout=1,
                max_runtime=0.12,
            )
        self.assertEqual(context.exception.reason, "max_runtime")

    def test_background_child_process_does_not_hang_parent(self):
        script = (
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(2)'])\n"
            "print('parent finished', flush=True)\n"
        )
        started_at = time.monotonic()
        result = main.run_agent_command(
            [sys.executable, "-u", "-c", script],
            os.getcwd(),
            timeout=1,
            max_runtime=0,
        )
        elapsed = time.monotonic() - started_at
        self.assertEqual(result.returncode, 0)
        self.assertIn("parent finished", result.stdout)
        self.assertLess(elapsed, 0.75)

    def test_activity_probe_keeps_silent_agy_command_alive_while_transcript_updates(self):
        with tempfile.TemporaryDirectory() as temp_cli_dir:
            cid = "6628f9e7-eebd-4551-bb53-ffc98345b199"
            logs_dir = os.path.join(
                temp_cli_dir, "brain", cid, ".system_generated", "logs"
            )
            os.makedirs(logs_dir, exist_ok=True)
            transcript_path = os.path.join(logs_dir, "transcript.jsonl")
            launch_wall = time.time()
            script = (
                "import time, sys\n"
                f"p = {transcript_path!r}\n"
                "for idx in range(7):\n"
                "    with open(p, 'a', encoding='utf-8') as f:\n"
                "        f.write(f'{{\"step_index\": {idx}}}\\n')\n"
                "    time.sleep(0.035)\n"
                "print('completed long task', flush=True)\n"
            )
            with mock.patch.object(main, "ALL_ANTIGRAVITY_CLI_DIRS", [temp_cli_dir]):
                probe = main._make_agy_disk_activity_probe(
                    ["agy", "--conversation", cid, "--continue"],
                    launch_wall,
                )
                result = main.run_agent_command(
                    [sys.executable, "-u", "-c", script],
                    os.getcwd(),
                    timeout=0.09,
                    max_runtime=0,
                    activity_probe=probe,
                )
            self.assertEqual(result.returncode, 0)
            self.assertIn("completed long task", result.stdout)

            # Once transcript activity stops completely, idle timeout must still trigger.
            with mock.patch.object(main, "ALL_ANTIGRAVITY_CLI_DIRS", [temp_cli_dir]):
                frozen_probe = main._make_agy_disk_activity_probe(
                    ["agy", "--conversation", cid, "--continue"],
                    time.time() + 1.0,
                )
                with self.assertRaises(main.AgentCommandTimeout) as ctx:
                    main.run_agent_command(
                        [sys.executable, "-c", "import time; time.sleep(1)"],
                        os.getcwd(),
                        timeout=0.06,
                        max_runtime=0,
                        activity_probe=frozen_probe,
                    )
                self.assertEqual(ctx.exception.reason, "idle")


class CliManagerTests(unittest.TestCase):
    def setUp(self):
        cli_manager._runtime_state.clear()
        cli_manager.reset_provider_health_metrics()
        with cli_manager._probe_cache_lock:
            cli_manager._probe_version_cache.clear()

    def test_parse_cli_requirements_uses_pip_safe_comments(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as file:
            file.write(
                "fastapi>=0.139,<1\n"
                "# kookai-cli: agy\n"
                "# kookai-cli: claude\n"
                "# kookai-cli: codex\n"
                "# kookai-cli: kimi\n"
                "# kookai-cli: grok\n"
                "# kookai-cli: unknown\n"
                "# kookai-cli: codex\n"
            )
            path = file.name
        try:
            self.assertEqual(
                cli_manager.parse_cli_requirements(path),
                ["agy", "claude", "codex", "kimi", "grok"],
            )
        finally:
            os.unlink(path)

    def test_install_cli_skips_an_existing_executable(self):
        installed = {
            "id": "codex",
            "name": "OpenAI Codex",
            "installed": True,
            "status": "installed",
            "version": "codex 1.2.3",
            "message": "",
        }
        with (
            mock.patch.object(cli_manager, "inspect_cli", return_value=installed),
            mock.patch.object(cli_manager, "_install_npm_package") as npm_install,
        ):
            result = cli_manager.install_cli("codex")
        self.assertTrue(result["installed"])
        npm_install.assert_not_called()

    def test_install_cli_records_installer_failure(self):
        failed = completed(returncode=1, stderr="npm permission denied")
        with (
            mock.patch.object(
                cli_manager,
                "resolve_cli_executable",
                return_value=None,
            ),
            mock.patch.object(
                cli_manager,
                "_install_npm_package",
                return_value=failed,
            ),
        ):
            result = cli_manager.install_cli("claude")
        self.assertEqual(result["status"], "error")
        self.assertIn("npm permission denied", result["message"])

    def test_npm_installer_falls_back_to_user_owned_prefix(self):
        with (
            mock.patch.object(cli_manager.shutil, "which", return_value="/usr/bin/npm"),
            mock.patch.object(
                cli_manager,
                "_run_installer",
                side_effect=[
                    completed(returncode=1, stderr="EACCES"),
                    completed(returncode=0, stdout="installed"),
                ],
            ) as run_installer,
            mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=False),
        ):
            result = cli_manager._install_npm_package("@openai/codex")
        self.assertEqual(result.returncode, 0)
        fallback_command = run_installer.call_args_list[1].args[0]
        self.assertIn("--prefix", fallback_command)
        self.assertIn(
            os.path.normpath(os.path.expanduser("~/.local")),
            fallback_command,
        )

    def test_grok_uses_official_installer_and_login_command(self):
        definition = cli_manager.CLI_DEFINITIONS["grok"]

        self.assertEqual(definition.install_source, "https://x.ai/cli/install.sh")
        self.assertEqual(definition.connect_args, ("login",))
        self.assertEqual(definition.executable, "grok")

    def test_deepseek_uses_native_installer_and_login_command(self):
        definition = cli_manager.CLI_DEFINITIONS["deepseek"]

        self.assertEqual(definition.install_kind, "native_deepseek")
        self.assertEqual(definition.connect_args, ("login",))
        self.assertEqual(definition.executable, "deepcode")

    def test_install_cli_native_deepseek_success(self):
        installed_flag = {"installed": False}

        def mock_resolve(cid):
            return "/home/user/.deepseek/bin/deepcode" if installed_flag["installed"] else None

        def mock_install():
            installed_flag["installed"] = True
            return completed(returncode=0, stdout="DeepSeek Code CLI v1.0.0")

        with (
            mock.patch.object(
                cli_manager,
                "resolve_cli_executable",
                side_effect=mock_resolve,
            ),
            mock.patch.object(
                cli_manager,
                "_run_probe",
                return_value=completed(returncode=0, stdout="DeepSeek Code CLI v1.0.0"),
            ),
            mock.patch.object(
                cli_manager,
                "_install_native_deepseek",
                side_effect=mock_install,
            ) as native_deepseek_install,
        ):
            result = cli_manager.install_cli("deepseek")
        self.assertTrue(result["installed"])
        self.assertEqual(result["status"], "installed")
        self.assertEqual(result["version"], "DeepSeek Code CLI v1.0.0")
        native_deepseek_install.assert_called_once()

    def test_install_native_deepseek_creates_executable_files(self):
        with tempfile.TemporaryDirectory() as temp_home:
            with (
                mock.patch.object(cli_manager.shutil, "which", return_value=None),
                mock.patch.dict(os.environ, {"HOME": temp_home, "USERPROFILE": temp_home}),
                mock.patch.object(os.path, "expanduser", side_effect=lambda p: p.replace("~", temp_home)),
            ):
                res = cli_manager._install_native_deepseek()
                self.assertEqual(res.returncode, 0)
                self.assertIn("DeepSeek Code CLI", res.stdout)
                bin_dir = os.path.join(temp_home, ".deepseek", "bin")
                self.assertTrue(os.path.isdir(bin_dir))
                self.assertTrue(os.path.isfile(os.path.join(bin_dir, "deepcode")))
                if os.name == "nt":
                    self.assertTrue(os.path.isfile(os.path.join(bin_dir, "deepcode.bat")))
                    self.assertTrue(os.path.isfile(os.path.join(bin_dir, "deepcode.cmd")))

    def test_launch_deepseek_login_opens_browser_and_terminal(self):
        with (
            mock.patch.object(
                cli_manager,
                "resolve_cli_executable",
                return_value="/usr/bin/deepcode",
            ),
            mock.patch.object(cli_manager, "sys_platform", return_value="linux"),
            mock.patch.object(
                cli_manager.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/xterm" if name == "xterm" else None,
            ),
            mock.patch.object(cli_manager.os, "name", "posix"),
            mock.patch.object(cli_manager.subprocess, "Popen") as popen,
            mock.patch.dict(os.environ, {"DISPLAY": ":0"}, clear=False),
            mock.patch("webbrowser.open") as mock_webbrowser,
        ):
            result = cli_manager.launch_cli_login("deepseek", "/tmp")
        self.assertTrue(result["launched"])
        mock_webbrowser.assert_called_once_with("https://platform.deepseek.com/api_keys")
        terminal_command = popen.call_args.args[0]
        self.assertIn("deepcode", terminal_command[-1])
        self.assertIn("login", terminal_command[-1])

    def test_launch_codex_login_opens_a_terminal(self):
        with (
            mock.patch.object(
                cli_manager,
                "resolve_cli_executable",
                return_value="/usr/bin/codex",
            ),
            mock.patch.object(cli_manager, "sys_platform", return_value="linux"),
            mock.patch.object(
                cli_manager.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/xterm" if name == "xterm" else None,
            ),
            mock.patch.object(cli_manager.os, "name", "posix"),
            mock.patch.object(cli_manager.subprocess, "Popen") as popen,
            mock.patch.dict(os.environ, {"DISPLAY": ":0"}, clear=False),
        ):
            result = cli_manager.launch_cli_login("codex", "/tmp")
        self.assertTrue(result["launched"])
        terminal_command = popen.call_args.args[0]
        self.assertIn("codex", terminal_command[-1])
        self.assertIn("login", terminal_command[-1])


class CliApiTests(unittest.TestCase):
    def setUp(self):
        cli_manager.reset_provider_health_metrics()

    @staticmethod
    def request(host):
        return SimpleNamespace(
            client=SimpleNamespace(host=host),
            headers={},
            query_params={},
        )

    def test_localhost_can_manage_cli_connections(self):
        self.assertTrue(
            main.can_manage_cli_connections(self.request("127.0.0.1"))
        )

    def test_remote_client_cannot_manage_cli_connections(self):
        with self.assertRaises(HTTPException) as context:
            main.verify_cli_admin(self.request("198.51.100.4"))
        self.assertEqual(context.exception.status_code, 403)

    def test_cli_status_rejects_remote_clients(self):
        with self.assertRaises(HTTPException) as context:
            asyncio.run(main.get_cli_status(self.request("198.51.100.4")))
        self.assertEqual(context.exception.status_code, 403)

    def test_cli_status_endpoint_reports_management_permission(self):
        statuses = [
            {
                "id": "codex",
                "name": "OpenAI Codex",
                "installed": True,
                "status": "installed",
            }
        ]
        with mock.patch.object(main, "get_cli_statuses", return_value=statuses):
            response = asyncio.run(
                main.get_cli_status(self.request("127.0.0.1"))
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'"can_manage":true', response.body)

    def test_run_selected_cli_automatic_failover(self):
        progress_events = []

        def mock_progress(evt_type, msg):
            progress_events.append((evt_type, msg))

        def mock_invoke(
            prov,
            prov_model,
            message,
            conversation_id,
            target,
            workspace,
            effort,
            speed,
            thinking,
            image_paths,
            progress_callback,
        ):
            if prov == "codex":
                return (
                    "⚠️ **Codex CLI Error (Exit Code 1)**\n\nRate limit exceeded",
                    "codex-cid-1",
                )
            elif prov == "agy":
                return "Hello from fallback agy provider", "agy-cid-2"
            return "❌ **Execution Error**: Unsupported", conversation_id

        with (
            mock.patch.object(main, "_invoke_provider_backend", side_effect=mock_invoke),
            mock.patch.object(
                main, "is_provider_available", side_effect=lambda p: p in {"codex", "agy"}
            ),
        ):
            reply, cid = main.run_selected_cli(
                message="Test failover",
                model_ui_name="5.6 Sol",
                conversation_id="conv-123",
                target="Sandbox",
                workspace="agy",
                provider="codex",
                progress_callback=mock_progress,
            )

        self.assertIn("Automatic Failover", reply)
        self.assertIn("failed over to **agy**", reply)
        self.assertIn("Hello from fallback agy provider", reply)
        self.assertEqual(cid, "agy-cid-2")
        self.assertTrue(
            any("failing over to 'agy'" in msg.lower() for _, msg in progress_events)
        )

    def test_is_execution_failure_detects_timeouts_and_cli_errors(self):
        self.assertTrue(main.is_execution_failure("⏱️ **Timeout Error**: The request to `agy` CLI exceeded the 600-second limit."))
        self.assertTrue(main.is_execution_failure("⏱️ **Timeout Error**: The `agy` CLI produced no output for 600 seconds and was stopped because it may be stuck."))
        self.assertTrue(main.is_execution_failure("⚠️ **agy CLI Error (Exit Code 1)**\n\n```\nError: timeout waiting for response\n```"))
        self.assertTrue(main.is_execution_failure("❌ **Execution Error**: Failed to run `agy` CLI."))
        self.assertFalse(main.is_execution_failure("Here is the completed code you requested."))

    def test_run_selected_cli_failover_on_timeout_error(self):
        progress_events = []

        def mock_progress(evt_type, msg):
            progress_events.append((evt_type, msg))

        def mock_invoke(
            prov,
            prov_model,
            message,
            conversation_id,
            target,
            workspace,
            effort,
            speed,
            thinking,
            image_paths,
            progress_callback,
        ):
            if prov == "agy":
                return (
                    "⚠️ **agy CLI Error (Exit Code 1)**\n\n```\nError: timeout waiting for response\n```",
                    conversation_id,
                )
            elif prov == "claude":
                return "Hello from Claude fallback", "claude-cid-1"
            return "❌ **Execution Error**: Unsupported", conversation_id

        with (
            mock.patch.object(main, "_invoke_provider_backend", side_effect=mock_invoke),
            mock.patch.object(
                main, "is_provider_available", side_effect=lambda p: p in {"agy", "claude"}
            ),
        ):
            reply, cid = main.run_selected_cli(
                message="Test timeout failover",
                model_ui_name="Gemini 3.7 Flash (High)",
                conversation_id="conv-456",
                target="Sandbox",
                workspace="agy",
                provider="agy",
                progress_callback=mock_progress,
            )

        self.assertIn("Automatic Failover", reply)
        self.assertIn("failed over to **claude**", reply)
        self.assertIn("Hello from Claude fallback", reply)
        self.assertEqual(cid, "claude-cid-1")

    def test_run_selected_cli_failover_to_agy_uses_gemini_4_argon_high(self):
        progress_events = []
        invocations = []

        def mock_progress(evt_type, msg):
            progress_events.append((evt_type, msg))

        def mock_invoke(
            prov,
            prov_model,
            message,
            conversation_id,
            target,
            workspace,
            effort,
            speed,
            thinking,
            image_paths,
            progress_callback,
        ):
            invocations.append((prov, prov_model))
            if prov == "claude":
                return (
                    "⚠️ **claude CLI Error (Exit Code 1)**\n\n```\nError: provider rate limited\n```",
                    conversation_id,
                )
            elif prov == "agy":
                return "Hello from agy fallback", "agy-cid-1"
            return "❌ **Execution Error**: Unsupported", conversation_id

        with (
            mock.patch.object(main, "_invoke_provider_backend", side_effect=mock_invoke),
            mock.patch.object(
                main, "is_provider_available", side_effect=lambda p: p in {"claude", "agy"}
            ),
        ):
            reply, cid = main.run_selected_cli(
                message="Test failover to agy",
                model_ui_name="Claude Sonnet 4.6 (Thinking)",
                conversation_id="conv-789",
                target="Sandbox",
                workspace="agy",
                provider="claude",
                progress_callback=mock_progress,
            )

        self.assertIn("Automatic Failover", reply)
        self.assertIn("failed over to **agy** (Gemini 4 Argon (High))", reply)
        self.assertIn("Hello from agy fallback", reply)
        self.assertEqual(cid, "agy-cid-1")
        self.assertEqual(len(invocations), 2)
        self.assertEqual(invocations[1], ("agy", "Gemini 4 Argon (High)"))

    def test_run_selected_cli_failover_to_codex_uses_6_1_sol(self):
        invocations = []

        def mock_invoke(
            prov,
            prov_model,
            message,
            conversation_id,
            target,
            workspace,
            effort,
            speed,
            thinking,
            image_paths,
            progress_callback,
        ):
            invocations.append((prov, prov_model))
            if prov == "claude":
                return "❌ **Execution Error**: provider unavailable", conversation_id
            if prov == "codex":
                return "Hello from the latest Codex fallback", "codex-cid-1"
            return "❌ **Execution Error**: Unsupported", conversation_id

        with (
            mock.patch.object(main, "_invoke_provider_backend", side_effect=mock_invoke),
            mock.patch.object(
                main, "is_provider_available", side_effect=lambda p: p == "codex"
            ),
        ):
            reply, cid = main.run_selected_cli(
                message="Test failover to Codex",
                model_ui_name="Claude Sonnet 4.6 (Thinking)",
                conversation_id="conv-codex-fallback",
                target="Sandbox",
                workspace="agy",
                provider="claude",
            )

        self.assertIn("failed over to **codex** (6.1 Sol)", reply)
        self.assertEqual(cid, "codex-cid-1")
        self.assertEqual(invocations, [("claude", "Claude Sonnet 4.6 (Thinking)"), ("codex", "6.1 Sol")])

    def test_run_agy_cli_recovers_from_timeout_response(self):
        calls = []

        def mock_run_command(cmd, cwd_path, timeout=600, progress_callback=None):
            calls.append(list(cmd))
            # First attempt with --continue returns timeout error
            if "--continue" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="Error: timeout waiting for response"
                )
            # Fallback fresh conversation succeeds
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Success response after recovery", stderr=""
            )

        with (
            mock.patch.object(main, "get_existing_db_ids", side_effect=[{"conv-existing"}, {"conv-existing", "conv-new"}]),
            mock.patch.object(main, "get_conversation_project", return_value="KookAI"),
            mock.patch.object(main, "run_agy_command", side_effect=mock_run_command),
            mock.patch.object(main, "kill_processes_locking_db") as mock_kill,
        ):
            reply, cid = main.run_agy_cli(
                message="Hello after timeout",
                model_ui_name="Gemini 3.7 Flash (High)",
                conversation_id="conv-existing",
                target="Sandbox",
                workspace="KookAI",
            )

        self.assertEqual(reply, "Success response after recovery")
        self.assertEqual(cid, "conv-new")
        self.assertTrue(mock_kill.called)
        self.assertGreaterEqual(len(calls), 2)
        self.assertIn("--print-timeout", calls[0])
        timeout_index = calls[0].index("--print-timeout")
        self.assertEqual(calls[0][timeout_index + 1], main.AGY_PRINT_TIMEOUT)
        # Verify fallback command removed --continue and --conversation
        self.assertNotIn("--continue", calls[-1])
        self.assertNotIn("--conversation", calls[-1])

    def test_run_agy_cli_multi_turn_session_continuation(self):
        calls = []
        known_dbs = {"db-initial"}

        def mock_run_command(cmd, cwd_path, timeout=600, progress_callback=None):
            calls.append(list(cmd))
            known_dbs.add("new-cid-uuid-1")
            return subprocess.CompletedProcess(cmd, 0, stdout="Reply from turn", stderr="")

        with (
            mock.patch.object(main, "get_existing_db_ids", side_effect=lambda: set(known_dbs)),
            mock.patch.object(main, "get_conversation_project", return_value="KookAI"),
            mock.patch.object(main, "run_agy_command", side_effect=mock_run_command),
        ):
            # Turn 1: frontend sends temporary conversation id
            reply1, cid1 = main.run_agy_cli(
                message="Turn 1 prompt",
                model_ui_name="Gemini 3.8 Flash (High)",
                conversation_id="temp_user_conv_1",
                target="Sandbox",
                workspace="KookAI",
            )
            self.assertEqual(cid1, "new-cid-uuid-1")
            self.assertNotIn("--continue", calls[0])
            self.assertNotIn("--conversation", calls[0])

            # Turn 2: frontend sends resolved cid
            reply2, cid2 = main.run_agy_cli(
                message="Turn 2 prompt",
                model_ui_name="Gemini 3.8 Flash (High)",
                conversation_id=cid1,
                target="Sandbox",
                workspace="KookAI",
            )
            self.assertEqual(cid2, "new-cid-uuid-1")
            self.assertIn("--continue", calls[1])
            self.assertIn("--conversation", calls[1])
            convo_idx = calls[1].index("--conversation")
            self.assertEqual(calls[1][convo_idx + 1], "new-cid-uuid-1")

    def test_run_agy_cli_synthesizes_history_when_not_continuing(self):
        calls = []

        def mock_run_command(cmd, cwd_path, timeout=600, progress_callback=None):
            calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="Reply with memory", stderr="")

        test_cid = "cross_provider_conv_1"
        main.in_memory_chats[test_cid] = [
            {"role": "user", "content": "My secret code is 4242"},
            {"role": "assistant", "content": "I have remembered your secret code."},
        ]

        try:
            with (
                mock.patch.object(main, "get_existing_db_ids", return_value=set()),
                mock.patch.object(main, "run_agy_command", side_effect=mock_run_command),
            ):
                reply, cid = main.run_agy_cli(
                    message="What was my code?",
                    model_ui_name="Gemini 3.8 Flash (High)",
                    conversation_id=test_cid,
                    target="Sandbox",
                    workspace="KookAI",
                )
                sent_prompt = calls[0][-1]
                self.assertIn("[Previous Conversation History]", sent_prompt)
                self.assertIn("My secret code is 4242", sent_prompt)
                self.assertIn("[End of Previous Conversation History]", sent_prompt)
                self.assertIn("What was my code?", sent_prompt)
        finally:
            main.in_memory_chats.pop(test_cid, None)

    def test_get_existing_db_ids_includes_antigravity_cli(self):
        dbs = main.get_existing_db_ids()
        # Ensure that active antigravity-cli directory DBs are discovered
        self.assertIsInstance(dbs, set)
        self.assertGreater(len(dbs), 0)

    def test_run_agy_cli_does_not_failover_when_stdout_mentions_timeout_on_exit_0(self):
        calls = []

        def mock_run_command(cmd, cwd_path, timeout=None, progress_callback=None, **kwargs):
            calls.append(list(cmd))
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Here is how to configure socket timeout and avoid locked files.", stderr=""
            )

        with (
            mock.patch.object(main, "get_existing_db_ids", return_value={"conv-123"}),
            mock.patch.object(main, "get_conversation_project", return_value="KookAI"),
            mock.patch.object(main, "run_agy_command", side_effect=mock_run_command),
            mock.patch.object(main, "kill_processes_locking_db") as mock_kill,
        ):
            reply, cid = main.run_agy_cli(
                message="Tell me about timeouts",
                model_ui_name="Gemini 3.8 Flash (High)",
                conversation_id="conv-123",
                target="Sandbox",
                workspace="KookAI",
            )

        self.assertEqual(reply, "Here is how to configure socket timeout and avoid locked files.")
        self.assertEqual(cid, "conv-123")
        self.assertFalse(mock_kill.called)
        self.assertEqual(len(calls), 1)

    def test_cleanup_stale_npm_temp_dirs_removes_only_dot_staging_dirs(self):
        with tempfile.TemporaryDirectory() as prefix:
            scope_dir = os.path.join(prefix, "lib", "node_modules", "@openai")
            stale_dir = os.path.join(scope_dir, ".codex-XCNbUSl9")
            live_dir = os.path.join(scope_dir, "codex")
            os.makedirs(stale_dir)
            os.makedirs(live_dir)
            cli_manager._cleanup_stale_npm_temp_dirs("@openai/codex", (prefix,))
            self.assertFalse(os.path.exists(stale_dir))
            self.assertTrue(os.path.isdir(live_dir))

    def test_run_probe_uses_extended_timeout_for_agy_binary(self):
        with mock.patch.object(cli_manager.subprocess, "run", return_value=completed(0, "agy 1.0")) as run_mock:
            cli_manager._run_probe("/root/.local/bin/agy", ("--version",))
            self.assertEqual(run_mock.call_args.kwargs.get("timeout"), 25)
            cli_manager._run_probe("/usr/bin/codex", ("--version",))
            self.assertEqual(run_mock.call_args.kwargs.get("timeout"), 8)

    def test_inspect_cli_reuses_probe_version_from_resolve(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as file:
            fake_exe = file.name
        try:
            with (
                mock.patch.object(cli_manager, "_known_cli_candidates", return_value=[fake_exe]),
                mock.patch.object(cli_manager, "_run_probe", return_value=completed(0, "tool 2.0")) as run_probe,
            ):
                status = cli_manager.inspect_cli("codex")
            self.assertTrue(status["installed"])
            self.assertEqual(status["version"], "tool 2.0")
            run_probe.assert_called_once()
        finally:
            os.unlink(fake_exe)

    def test_get_cli_statuses_preserves_order_concurrently(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as file:
            file.write("# kookai-cli: codex\n# kookai-cli: claude\n# kookai-cli: qwen\n")
            req_path = file.name
        try:
            delays = {"codex": 0.04, "claude": 0.01, "qwen": 0.02}

            def fake_inspect(cli_id, *, required=True):
                time.sleep(delays[cli_id])
                return {"id": cli_id, "required": required, "installed": True, "status": "installed"}

            with mock.patch.object(cli_manager, "inspect_cli", side_effect=fake_inspect):
                results = cli_manager.get_cli_statuses(req_path)
            self.assertEqual([item["id"] for item in results], ["codex", "claude", "qwen"])
        finally:
            os.unlink(req_path)

    def test_agy_print_timeout_defaults_to_zero_without_30m_cutoff(self):
        self.assertEqual(main.AGY_PRINT_TIMEOUT, "0")

    def test_is_execution_failure_detects_upstream_api_402_and_muse_stub(self):
        self.assertTrue(
            main.is_execution_failure(
                "[Meta API Error 402]: Billing verification failed. Billing Issue."
            )
        )
        self.assertTrue(
            main.is_execution_failure(
                "Note: To enable cloud completions, please add a billing payment method at https://dev.meta.ai/billing"
            )
        )

    def test_run_selected_cli_rejects_muse_402_failover_and_trips_health_circuit(self):
        def mock_invoke(
            prov,
            prov_model,
            message,
            conversation_id,
            target,
            workspace,
            effort,
            speed,
            thinking,
            image_paths,
            progress_callback,
        ):
            if prov == "agy":
                return (
                    "⚠️ **agy CLI Error (Exit Code 1)**\n\n```\nError: backend unavailable\n```",
                    conversation_id,
                )
            if prov == "muse":
                return (
                    "[Meta API Error 402]: Billing verification failed. Billing Issue.",
                    "muse_muse_session_123",
                )
            if prov == "deepseek":
                return ("Recovered via DeepSeek", "deepseek_ok_1")
            return ("❌ **Execution Error**: Unavailable", conversation_id)

        with (
            mock.patch.object(main, "_invoke_provider_backend", side_effect=mock_invoke),
            mock.patch.object(
                main,
                "is_provider_available",
                side_effect=lambda p: p in {"agy", "muse", "deepseek"},
            ),
        ):
            reply, cid = main.run_selected_cli(
                message="Quick prompt",
                model_ui_name="Gemini 4 Carbon (High)",
                conversation_id="agy-orig-cid",
                target="Real",
                workspace="TornRacing",
                provider="agy",
            )

        self.assertNotIn("failed over to **muse**", reply)
        self.assertNotEqual(cid, "muse_muse_session_123")
        self.assertIn("failed over to **deepseek**", reply)
        self.assertEqual(cid, "deepseek_ok_1")
        self.assertTrue(cli_manager.is_provider_circuit_open("muse"))
        # Healthy candidates sort ahead of 402-tripped muse without deadlocking.
        ranked = cli_manager.get_prioritized_providers(["muse", "deepseek", "xai"])
        self.assertEqual(ranked[-1], "muse")

    def test_run_selected_cli_skips_blind_failover_after_long_running_primary_turn(self):
        invocations = []

        def mock_invoke(
            prov,
            prov_model,
            message,
            conversation_id,
            target,
            workspace,
            effort,
            speed,
            thinking,
            image_paths,
            progress_callback,
        ):
            invocations.append(prov)
            time.sleep(0.06)
            return (
                "⏱️ **Timeout Error**: The `agy` CLI produced no output for 1800 seconds and was stopped because it may be stuck.",
                "6628f9e7-eebd-4551-bb53-ffc98345b199",
            )

        with (
            mock.patch.object(main, "FAILOVER_MAX_PRIMARY_ELAPSED_SECONDS", 0.03),
            mock.patch.object(main, "_invoke_provider_backend", side_effect=mock_invoke),
            mock.patch.object(main, "is_provider_available", return_value=True),
        ):
            reply, cid = main.run_selected_cli(
                message="ฉากสนามหลวงเอาธงชาติไทยกับธงสีฟ้าออก",
                model_ui_name="Gemini 4 Carbon (High)",
                conversation_id="6628f9e7-eebd-4551-bb53-ffc98345b199",
                target="Real",
                workspace="TornRacing",
                provider="agy",
            )

        self.assertEqual(invocations, ["agy"])
        self.assertNotIn("Automatic Failover", reply)
        self.assertIn("Timeout Error", reply)
        self.assertEqual(cid, "6628f9e7-eebd-4551-bb53-ffc98345b199")

    def test_run_agy_cli_skips_duplicate_retry_after_long_running_turn(self):
        calls = []

        def mock_run_command(cmd, cwd_path, timeout=600, progress_callback=None):
            calls.append(list(cmd))
            time.sleep(0.06)
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="Error: print timeout exceeded after 30m"
            )

        with (
            mock.patch.object(main, "AGY_RECOVERY_MAX_ELAPSED_SECONDS", 0.03),
            mock.patch.object(main, "get_existing_db_ids", return_value={"conv-existing"}),
            mock.patch.object(main, "get_conversation_project", return_value="TornRacing"),
            mock.patch.object(main, "run_agy_command", side_effect=mock_run_command),
            mock.patch.object(main, "kill_processes_locking_db") as mock_kill,
        ):
            reply, cid = main.run_agy_cli(
                message="ฉากสนามหลวงเอาธงชาติไทยกับธงสีฟ้าออก",
                model_ui_name="Gemini 4 Carbon (High)",
                conversation_id="conv-existing",
                target="Real",
                workspace="TornRacing",
            )

        self.assertEqual(len(calls), 1)
        self.assertFalse(mock_kill.called)
        self.assertEqual(cid, "conv-existing")
        self.assertIn("agy CLI Error", reply)


if __name__ == "__main__":
    unittest.main()

