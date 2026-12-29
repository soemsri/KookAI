"""Tests for /api/upload-media collision safety on rapid multi-image uploads."""

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

import main


class _FrozenDateTime:
    @classmethod
    def now(cls):
        class _Now:
            @staticmethod
            def timestamp():
                return 1700000000.123
        return _Now()


class UploadMediaCollisionTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_millisecond_uploads_create_five_distinct_files_and_pending_entries(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cli_dir = os.path.join(tmp_dir, "cli")
            data_dir = os.path.join(tmp_dir, "data")
            kookai_cli_dir = os.path.join(tmp_dir, "kookai_cli")
            os.makedirs(cli_dir, exist_ok=True)

            client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app, client=("127.0.0.1", 1234)),
                base_url="http://kookai.test",
            )
            try:
                with (
                    mock.patch.object(main, "ANTIGRAVITY_CLI_DIR", cli_dir),
                    mock.patch.object(main, "ANTIGRAVITY_DATA_DIR", data_dir),
                    mock.patch.object(main, "KOOKAI_CLI_DIR", kookai_cli_dir),
                    mock.patch.dict(main.pending_media, {}, clear=True),
                    mock.patch.dict(main.convo_id_mapping, {}, clear=True),
                    mock.patch.object(main.datetime, "datetime", _FrozenDateTime),
                ):
                    responses = []
                    for idx in range(5):
                        resp = await client.post(
                            "/api/upload-media?conversation_id=temp_multi_img&filename=photo.jpg",
                            content=f"image-bytes-{idx}".encode("utf-8"),
                            headers={"Content-Type": "application/octet-stream"},
                        )
                        self.assertEqual(resp.status_code, 200)
                        responses.append(resp.json())

                    filenames = [item["filename"] for item in responses]
                    paths = [item["path"] for item in responses]
                    self.assertEqual(len(set(filenames)), 5)
                    self.assertEqual(len(set(paths)), 5)
                    self.assertEqual(len(main.pending_media["temp_multi_img"]), 5)
                    self.assertEqual(main.pending_media["temp_multi_img"], paths)

                    for idx, path in enumerate(paths):
                        self.assertTrue(os.path.isfile(path))
                        with open(path, "rb") as f:
                            self.assertEqual(f.read(), f"image-bytes-{idx}".encode("utf-8"))
            finally:
                await client.aclose()


class MediaPersistenceAndServingTests(unittest.IsolatedAsyncioTestCase):
    def test_is_allowed_media_path_accepts_all_cli_roots_and_survives_cross_drive_value_error(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            kookai_cli_dir = os.path.join(tmp_dir, "kookai_cli")
            agy_cli_dir = os.path.join(tmp_dir, "agy_cli")
            data_dir = os.path.join(tmp_dir, "data")
            outside_dir = os.path.join(tmp_dir, "outside")
            for directory in (kookai_cli_dir, agy_cli_dir, data_dir, outside_dir):
                os.makedirs(directory, exist_ok=True)

            kookai_img = os.path.join(kookai_cli_dir, "brain", "cid_1", "media__1.jpg")
            agy_img = os.path.join(agy_cli_dir, "brain", "cid_2", "media__2.png")
            data_img = os.path.join(data_dir, "brain", "cid_3", "media__3.webp")
            outside_img = os.path.join(outside_dir, "secret.png")
            for p in (kookai_img, agy_img, data_img, outside_img):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as f:
                    f.write(b"img")

            orig_commonpath = os.path.commonpath

            def fake_commonpath(paths):
                # Simulate Windows cross-drive ValueError on APP_DIR (e.g. D: vs C:)
                if any(os.path.realpath(main.APP_DIR) == p for p in paths):
                    raise ValueError("Paths don't have the same drive")
                return orig_commonpath(paths)

            with (
                mock.patch.object(main, "KOOKAI_CLI_DIR", kookai_cli_dir),
                mock.patch.object(main, "ANTIGRAVITY_CLI_DIR", agy_cli_dir),
                mock.patch.object(main, "ANTIGRAVITY_DATA_DIR", data_dir),
                mock.patch.object(main, "ALL_ANTIGRAVITY_CLI_DIRS", []),
                mock.patch.object(main.os.path, "commonpath", side_effect=fake_commonpath),
            ):
                self.assertEqual(main.is_allowed_media_path(kookai_img), os.path.realpath(kookai_img))
                self.assertEqual(main.is_allowed_media_path(agy_img), os.path.realpath(agy_img))
                self.assertEqual(main.is_allowed_media_path(data_img), os.path.realpath(data_img))
                self.assertEqual(
                    main.is_allowed_media_path(Path(kookai_img).as_uri()),
                    os.path.realpath(kookai_img),
                )
                self.assertIsNone(main.is_allowed_media_path(outside_img))
                self.assertIsNone(main.is_allowed_media_path("/etc/passwd"))
                self.assertIsNone(main.is_allowed_media_path(os.path.join(kookai_cli_dir, "..", "outside", "secret.png")))

    def test_strip_file_uri_prefix_windows_drive_letter(self):
        with mock.patch.object(main.os, "name", "nt"):
            self.assertEqual(
                main._strip_file_uri_prefix("file:///C:/Users/PC/.gemini/kookai-cli/brain/cid/media__1.jpg"),
                "C:/Users/PC/.gemini/kookai-cli/brain/cid/media__1.jpg",
            )
            self.assertEqual(
                main._strip_file_uri_prefix("file://C:/Users/PC/img.png"),
                "C:/Users/PC/img.png",
            )

    async def test_reopen_conversation_rewrites_and_serves_uploaded_image_bytes(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cli_dir = os.path.join(tmp_dir, "cli")
            data_dir = os.path.join(tmp_dir, "data")
            kookai_cli_dir = os.path.join(tmp_dir, "kookai_cli")
            for d in (cli_dir, data_dir, kookai_cli_dir):
                os.makedirs(d, exist_ok=True)
            canonical_file = os.path.join(data_dir, "conversations.json")

            client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app, client=("127.0.0.1", 1234)),
                base_url="http://kookai.test",
            )
            try:
                image_bytes = b"\x89PNG\r\n\x1a\nfake-image-payload"
                with (
                    mock.patch.object(main, "ANTIGRAVITY_CLI_DIR", cli_dir),
                    mock.patch.object(main, "ANTIGRAVITY_DATA_DIR", data_dir),
                    mock.patch.object(main, "KOOKAI_CLI_DIR", kookai_cli_dir),
                    mock.patch.object(main, "CANONICAL_CONVERSATIONS_FILE", canonical_file),
                    mock.patch.object(main, "ALL_ANTIGRAVITY_CLI_DIRS", [cli_dir, kookai_cli_dir, data_dir]),
                    mock.patch.dict(main.pending_media, {}, clear=True),
                    mock.patch.dict(main.in_memory_chats, {}, clear=True),
                    mock.patch.dict(main.convo_id_mapping, {}, clear=True),
                ):
                    upload_resp = await client.post(
                        "/api/upload-media?conversation_id=temp_reopen_cid&filename=photo.png",
                        content=image_bytes,
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    self.assertEqual(upload_resp.status_code, 200)
                    uploaded_path = upload_resp.json()["path"]

                    file_uri = main._to_local_file_uri(uploaded_path)
                    main.persist_canonical_conversation(
                        conversation_id="resolved_reopen_cid",
                        project="KookAI",
                        model="gemini-3-flash",
                        provider="agy",
                        messages=[
                            {"role": "user", "content": f"![Attached Image]({file_uri})\n\nCheck this image"},
                            {"role": "assistant", "content": "Looks good!"},
                        ],
                    )

                    convo_resp = await client.get("/api/conversation/resolved_reopen_cid")
                    self.assertEqual(convo_resp.status_code, 200)
                    messages = convo_resp.json()["messages"]
                    self.assertEqual(len(messages), 2)
                    match = re.search(r"!\[Attached Image\]\((/api/media/[^)]+)\)", messages[0]["content"])
                    self.assertIsNotNone(match, f"Expected rewritten /api/media URL in {messages[0]['content']}")
                    media_url = match.group(1)

                    media_resp = await client.get(media_url)
                    self.assertEqual(media_resp.status_code, 200)
                    self.assertEqual(media_resp.content, image_bytes)
            finally:
                await client.aclose()

    async def test_inflight_chat_task_replays_rewritten_user_visible_image(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            kookai_cli_dir = os.path.join(tmp_dir, "kookai_cli")
            img_path = os.path.join(kookai_cli_dir, "brain", "cid_inflight", "media__99.jpg")
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            with open(img_path, "wb") as f:
                f.write(b"inflight-bytes")

            client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app, client=("127.0.0.1", 1234)),
                base_url="http://kookai.test",
            )
            try:
                with (
                    mock.patch.object(main, "KOOKAI_CLI_DIR", kookai_cli_dir),
                    mock.patch.object(main, "ALL_ANTIGRAVITY_CLI_DIRS", [kookai_cli_dir]),
                    mock.patch.dict(main.in_memory_chats, {}, clear=True),
                    mock.patch.dict(main.pending_media, {}, clear=True),
                    mock.patch.dict(
                        main.chat_tasks,
                        {
                            "task_1": {
                                "status": "running",
                                "conversation_id": "cid_inflight",
                                "workspace": "KookAI",
                                "provider": "agy",
                                "model": "gemini-3-flash",
                                "message": "Describe image",
                                "user_visible_message": f"![Attached Image]({main._to_local_file_uri(img_path)})\n\nDescribe image",
                            }
                        },
                        clear=True,
                    ),
                ):
                    resp = await client.get("/api/conversation/cid_inflight")
                    self.assertEqual(resp.status_code, 200)
                    msgs = resp.json()["messages"]
                    self.assertEqual(len(msgs), 1)
                    self.assertIn("/api/media/media__99.jpg?path=", msgs[0]["content"])
                    self.assertIn("Describe image", msgs[0]["content"])
            finally:
                await client.aclose()

    def test_build_chat_response_pops_pending_media_stored_under_conversation_id(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            kookai_cli_dir = os.path.join(tmp_dir, "kookai_cli")
            img_path = os.path.join(kookai_cli_dir, "brain", "temp_cid", "media__55.heic")
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            with open(img_path, "wb") as f:
                f.write(b"heic-bytes")

            fake_model = {
                "id": "gemini-3-flash",
                "provider": "agy",
                "capabilities": {"thinking": False, "thinking_required": False, "effort": []},
            }
            req = main.ChatRequest(
                message="What is this?",
                model="gemini-3-flash",
                workspace="KookAI",
                target="agy",
                conversation_id="temp_cid",
                provider="agy",
            )
            with (
                mock.patch.object(main, "resolve_chat_model", return_value=fake_model),
                mock.patch.object(main, "resolve_project_directory", return_value=tmp_dir),
                mock.patch.object(main, "resolve_workspace_dir_safely", return_value=tmp_dir),
                mock.patch.object(main, "get_workspace_alignment_context", return_value=""),
                mock.patch.object(main, "run_selected_cli", return_value=("Done", "resolved_cid_55")),
                mock.patch.object(main, "persist_conversation_metadata"),
                mock.patch.object(main, "persist_canonical_conversation"),
                mock.patch.dict(main.convo_id_mapping, {"KookAI:temp_cid": "mapped_provider_cid"}, clear=True),
                mock.patch.dict(main.pending_media, {"temp_cid": [img_path]}, clear=True),
                mock.patch.dict(main.in_memory_chats, {}, clear=True),
                mock.patch.dict(main.chat_tasks, {"t_55": {"status": "running"}}, clear=True),
            ):
                result = main.build_chat_response(req, task_id="t_55")
                self.assertEqual(result["conversation_id"], "resolved_cid_55")
                self.assertEqual(main.pending_media, {})
                stored_user_msg = main.in_memory_chats["resolved_cid_55"][0]["content"]
                self.assertIn("media__55.heic", stored_user_msg)
                self.assertIn("media__55.heic", main.chat_tasks["t_55"]["user_visible_message"])

    async def test_agy_receives_image_path_and_add_dir_without_file_uri_markdown(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_dir = os.path.join(tmp_dir, "workspace_bestland")
            kookai_cli_dir = os.path.join(tmp_dir, "kookai_cli")
            cli_dir = os.path.join(tmp_dir, "missing_agy_cli")
            data_dir = os.path.join(tmp_dir, "missing_agy_data")
            os.makedirs(workspace_dir, exist_ok=True)
            os.makedirs(kookai_cli_dir, exist_ok=True)

            client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app, client=("127.0.0.1", 1234)),
                base_url="http://kookai.test",
            )
            try:
                captured_agy = {}

                def fake_run_agy_cmd(cmd, cwd, **kwargs):
                    import subprocess
                    captured_agy["cmd"] = list(cmd)
                    captured_agy["cwd"] = cwd
                    return subprocess.CompletedProcess(cmd, 0, stdout="ดึงด้วย vision-crawler ครับ", stderr="")

                fake_model = {
                    "id": "Gemini 4 Carbon (High)",
                    "provider": "agy",
                    "capabilities": {"thinking": True, "thinking_required": False, "effort": []},
                }
                with (
                    mock.patch.object(main, "ANTIGRAVITY_CLI_DIR", cli_dir),
                    mock.patch.object(main, "ANTIGRAVITY_DATA_DIR", data_dir),
                    mock.patch.object(main, "KOOKAI_CLI_DIR", kookai_cli_dir),
                    mock.patch.object(main, "resolve_chat_model", return_value=fake_model),
                    mock.patch.object(main, "resolve_project_directory", return_value=workspace_dir),
                    mock.patch.object(main, "resolve_workspace_dir_safely", return_value=workspace_dir),
                    mock.patch.object(main, "get_workspace_alignment_context", return_value=""),
                    mock.patch.object(main, "get_existing_db_ids", return_value=set()),
                    mock.patch.object(main, "run_agy_command", side_effect=fake_run_agy_cmd),
                    mock.patch.object(main, "persist_conversation_metadata"),
                    mock.patch.object(main, "persist_canonical_conversation"),
                    mock.patch.dict(main.pending_media, {}, clear=True),
                    mock.patch.dict(main.convo_id_mapping, {}, clear=True),
                    mock.patch.dict(main.in_memory_chats, {}, clear=True),
                    mock.patch.dict(main.chat_tasks, {"t_agy_img": {"status": "running"}}, clear=True),
                ):
                    up = await client.post(
                        "/api/upload-media?conversation_id=temp_Bestland_1&filename=listing.jpg",
                        content=b"\xff\xd8\xff\xe0fake-jpeg-bytes",
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    self.assertEqual(up.status_code, 200)
                    uploaded_path = os.path.normpath(up.json()["path"])
                    media_dir = os.path.abspath(os.path.dirname(uploaded_path))

                    req = main.ChatRequest(
                        message="ดูให้หน่อยว่ารายการนี้มันถูกดึงด้วย crawler ตัวไหน",
                        model="Gemini 4 Carbon (High)",
                        workspace="Bestland",
                        target="Sandbox",
                        conversation_id="temp_Bestland_1",
                        provider="agy",
                    )
                    res = main.build_chat_response(req, task_id="t_agy_img")
                    visible_msg = main.chat_tasks["t_agy_img"]["user_visible_message"]
                    persisted_msg = main.in_memory_chats[res["conversation_id"]][0]["content"]

                self.assertEqual(res["reply"], "ดึงด้วย vision-crawler ครับ")
                cmd = captured_agy["cmd"]
                print_idx = cmd.index("--print")
                cli_prompt = cmd[print_idx + 1]
                self.assertIn("--sandbox", cmd)
                add_dirs = [cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok == "--add-dir"]
                self.assertIn(workspace_dir, add_dirs)
                self.assertIn(media_dir, add_dirs)
                self.assertIn(f"[Attached Image File: {uploaded_path}]", cli_prompt)
                self.assertIn("read_file", cli_prompt)
                self.assertNotIn("![Attached Image](file://", cli_prompt)
                # UI-visible message and canonical history still contain the local file URI Markdown
                self.assertIn("![Attached Image](file:///", visible_msg)
                self.assertIn("![Attached Image](file:///", persisted_msg)
            finally:
                await client.aclose()

    def test_empty_caption_with_image_and_document_builds_clean_prompt_and_visible_message(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_dir = os.path.join(tmp_dir, "ws")
            media_dir = os.path.join(tmp_dir, "media")
            os.makedirs(workspace_dir, exist_ok=True)
            os.makedirs(media_dir, exist_ok=True)
            img_path = os.path.join(media_dir, "media__1.png")
            pdf_path = os.path.join(media_dir, "media__2.pdf")
            with open(img_path, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\n")
            with open(pdf_path, "wb") as f:
                f.write(b"%PDF-1.4")

            captured = {}

            def fake_selected_cli(prompt, model_ui, cid, target, ws, prov, effort, speed, thinking, image_paths, *a, **kw):
                captured["prompt"] = prompt
                captured["image_paths"] = list(image_paths or [])
                return ("Analyzed both", "resolved_empty_cap")

            fake_model = {
                "id": "Gemini 4 Carbon (High)",
                "provider": "agy",
                "capabilities": {"thinking": True, "thinking_required": False, "effort": []},
            }
            req = main.ChatRequest(
                message="",
                model="Gemini 4 Carbon (High)",
                workspace="KookAI",
                target="Sandbox",
                conversation_id="temp_empty_cap",
                provider="agy",
            )
            with (
                mock.patch.object(main, "resolve_chat_model", return_value=fake_model),
                mock.patch.object(main, "resolve_project_directory", return_value=workspace_dir),
                mock.patch.object(main, "resolve_workspace_dir_safely", return_value=workspace_dir),
                mock.patch.object(main, "get_workspace_alignment_context", return_value=""),
                mock.patch.object(main, "run_selected_cli", side_effect=fake_selected_cli),
                mock.patch.object(main, "persist_conversation_metadata"),
                mock.patch.object(main, "persist_canonical_conversation"),
                mock.patch.dict(main.pending_media, {"temp_empty_cap": [img_path, pdf_path]}, clear=True),
                mock.patch.dict(main.in_memory_chats, {}, clear=True),
                mock.patch.dict(main.chat_tasks, {"t_empty": {"status": "running"}}, clear=True),
            ):
                main.build_chat_response(req, task_id="t_empty")
                visible = main.chat_tasks["t_empty"]["user_visible_message"]

            self.assertIn("Please inspect and analyze the attached file(s).", captured["prompt"])
            self.assertIn(f"[Attached Image File: {os.path.normpath(img_path)}]", captured["prompt"])
            self.assertIn(f"[Attached Media File: {os.path.normpath(pdf_path)}]", captured["prompt"])
            self.assertEqual(
                captured["image_paths"],
                [os.path.normpath(img_path), os.path.normpath(pdf_path)],
            )
            self.assertTrue(visible.startswith("![Attached Image](file:///"))
            self.assertFalse(visible.endswith("\n\n"))

    def test_provider_failover_from_claude_to_agy_keeps_image_add_dir_and_omits_file_uri_markdown(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_dir = os.path.join(tmp_dir, "ws")
            media_dir = os.path.join(tmp_dir, "brain_media")
            os.makedirs(workspace_dir, exist_ok=True)
            os.makedirs(media_dir, exist_ok=True)
            img_path = os.path.join(media_dir, "media__77.jpg")
            with open(img_path, "wb") as f:
                f.write(b"\xff\xd8\xff\xe0jpeg")

            claude_cmds = []
            agy_cmds = []

            def fake_agent_cmd(cmd, cwd, **kwargs):
                claude_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Claude quota error")

            def fake_agy_cmd(cmd, cwd, **kwargs):
                agy_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout="Recovered via agy", stderr="")

            fake_claude_model = {
                "id": "Sonnet 5.5",
                "provider": "claude",
                "capabilities": {"thinking": True, "thinking_required": False, "effort": ["Low", "Medium", "High"]},
            }
            req = main.ChatRequest(
                message="What is in this screenshot?",
                model="Sonnet 5.5",
                workspace="KookAI",
                target="Sandbox",
                conversation_id="temp_failover_img",
                provider="claude",
                effort="Medium",
            )
            with (
                mock.patch.object(main, "resolve_chat_model", return_value=fake_claude_model),
                mock.patch.object(main, "resolve_project_directory", return_value=workspace_dir),
                mock.patch.object(main, "resolve_workspace_dir_safely", return_value=workspace_dir),
                mock.patch.object(main, "get_workspace_alignment_context", return_value=""),
                mock.patch.object(main, "resolve_claude_executable", return_value="claude"),
                mock.patch.object(main, "run_agent_command", side_effect=fake_agent_cmd),
                mock.patch.object(main, "is_provider_available", side_effect=lambda p: p == "agy"),
                mock.patch.object(main, "get_existing_db_ids", return_value=set()),
                mock.patch.object(main, "run_agy_command", side_effect=fake_agy_cmd),
                mock.patch.object(main, "persist_conversation_metadata"),
                mock.patch.object(main, "persist_canonical_conversation"),
                mock.patch.object(main, "persist_claude_exchange", create=True),
                mock.patch.dict(main.pending_media, {"temp_failover_img": [img_path]}, clear=True),
                mock.patch.dict(main.in_memory_chats, {}, clear=True),
            ):
                res = main.build_chat_response(req)

            self.assertIn("Recovered via agy", res["reply"])
            self.assertEqual(len(claude_cmds), 1)
            self.assertEqual(len(agy_cmds), 1)
            claude_add_dirs = [claude_cmds[0][i + 1] for i, t in enumerate(claude_cmds[0][:-1]) if t == "--add-dir"]
            self.assertIn(os.path.abspath(media_dir), claude_add_dirs)
            agy_add_dirs = [agy_cmds[0][i + 1] for i, t in enumerate(agy_cmds[0][:-1]) if t == "--add-dir"]
            self.assertIn(os.path.abspath(media_dir), agy_add_dirs)
            agy_prompt = agy_cmds[0][agy_cmds[0].index("--print") + 1]
            self.assertIn(f"[Attached Image File: {os.path.normpath(img_path)}]", agy_prompt)
            self.assertNotIn("![Attached Image](file://", agy_prompt)

    def test_run_agy_cli_sanitizes_history_file_uri_markdown_and_adds_history_media_dir(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_dir = os.path.join(tmp_dir, "ws")
            old_media_dir = os.path.join(tmp_dir, "old_brain")
            os.makedirs(workspace_dir, exist_ok=True)
            os.makedirs(old_media_dir, exist_ok=True)
            old_img = os.path.join(old_media_dir, "media__old.png")
            with open(old_img, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\n")
            old_uri = main._to_local_file_uri(old_img)

            captured = {}

            def fake_agy_cmd(cmd, cwd, **kwargs):
                captured["cmd"] = list(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="Follow-up ok", stderr="")

            prior_chats = {
                "migrated_cid": [
                    {"role": "user", "content": f"![Attached Image]({old_uri})\n\nCheck first image"},
                    {"role": "assistant", "content": "Checked."},
                ]
            }
            with (
                mock.patch.object(main, "resolve_project_directory", return_value=workspace_dir),
                mock.patch.object(main, "get_existing_db_ids", return_value=set()),
                mock.patch.object(main, "run_agy_command", side_effect=fake_agy_cmd),
                mock.patch.dict(main.in_memory_chats, prior_chats, clear=True),
            ):
                reply, _ = main.run_agy_cli(
                    message="Compare with previous turn",
                    model_ui_name="Gemini 4 Carbon (High)",
                    conversation_id="migrated_cid",
                    target="Sandbox",
                    workspace="KookAI",
                )

            self.assertEqual(reply, "Follow-up ok")
            cmd = captured["cmd"]
            prompt_arg = cmd[cmd.index("--print") + 1]
            self.assertNotIn("file://", prompt_arg)
            self.assertIn(f"[Attached Image File: {os.path.normpath(old_img)}]", prompt_arg)
            add_dirs = [cmd[i + 1] for i, t in enumerate(cmd[:-1]) if t == "--add-dir"]
            self.assertIn(os.path.abspath(old_media_dir), add_dirs)

    def test_claude_qwen_and_codex_builders_handle_media_dirs_and_non_image_filtering(self):
        import claude_backend
        import codex_backend
        import qwen_backend

        with tempfile.TemporaryDirectory() as tmp_dir:
            media_dir = os.path.join(tmp_dir, "media")
            os.makedirs(media_dir, exist_ok=True)
            claude_cmd = claude_backend.build_claude_command(
                "claude",
                "hi",
                "Sonnet 5.5",
                target="Sandbox",
                add_dirs=[media_dir, media_dir],
            )
            self.assertEqual(claude_cmd.count("--add-dir"), 1)
            self.assertIn(os.path.abspath(media_dir), claude_cmd)

            local_claude_cmd = claude_backend.build_local_claude_command(
                "claude",
                "hi",
                "qwen4",
                target="Sandbox",
                add_dirs=[media_dir],
            )
            self.assertIn("--add-dir", local_claude_cmd)
            self.assertIn(os.path.abspath(media_dir), local_claude_cmd)

            qwen_cmd = qwen_backend.build_qwen_command(
                "qwen",
                "hi",
                "qwen4",
                "http://127.0.0.1:8099/v1",
                target="Sandbox",
                add_dirs=[media_dir],
            )
            self.assertIn("--add-dir", qwen_cmd)
            self.assertIn(os.path.abspath(media_dir), qwen_cmd)

            codex_cmd = codex_backend.build_codex_command(
                "codex",
                "hi",
                "5.6 Sol",
                target="Sandbox",
                image_paths=["C:/tmp/photo.png", "C:/tmp/report.pdf"],
            )
            self.assertIn("C:/tmp/photo.png", codex_cmd)
            self.assertNotIn("C:/tmp/report.pdf", codex_cmd)

    def test_direct_local_llm_supports_vision_image_url_and_rejects_text_only_models(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = os.path.join(tmp_dir, "pixel.png")
            raw_png = b"\x89PNG\r\n\x1a\nfake"
            with open(img_path, "wb") as f:
                f.write(raw_png)

            vision_model = {
                "id": "local-vision",
                "label": "Qwen VL (Local)",
                "provider": "local",
                "cli_model": "local/qwen-vl",
                "enabled": True,
                "capabilities": {"thinking": False, "vision": True},
            }
            text_only_model = {
                "id": "local-text",
                "label": "Qwen Text (Local)",
                "provider": "local",
                "cli_model": "local/qwen-text",
                "enabled": True,
                "capabilities": {"thinking": False, "vision": False},
            }
            catalog = {"models": [vision_model, text_only_model], "default_model": "local-vision"}

            with (
                mock.patch.object(main, "load_runtime_model_catalog", return_value=catalog),
                mock.patch.object(main, "should_use_claude_local_harness", return_value=False),
                mock.patch.object(main, "should_use_dsh_harness", return_value=False),
                mock.patch.object(main, "should_use_qwen_harness", return_value=False),
                mock.patch.object(main, "resolve_local_connection", return_value=("http://127.0.0.1:8099/v1", "")),
                mock.patch.object(main, "complete_local", return_value="Saw green pixel") as mock_complete,
                mock.patch.dict(main.in_memory_chats, {}, clear=True),
            ):
                reply, _ = main.run_local_llm(
                    "Describe image",
                    "local-vision",
                    "conv_vis_1",
                    "KookAI",
                    image_paths=[img_path],
                )
                self.assertEqual(reply, "Saw green pixel")
                sent_messages = mock_complete.call_args.args[1]
                user_blocks = sent_messages[-1]["content"]
                self.assertIsInstance(user_blocks, list)
                self.assertEqual(user_blocks[0], {"type": "text", "text": "Describe image"})
                self.assertTrue(
                    user_blocks[1]["image_url"]["url"].startswith("data:image/png;base64,")
                )

                with self.assertRaisesRegex(ValueError, "supports text chat only"):
                    main.run_local_llm(
                        "Describe image",
                        "local-text",
                        "conv_txt_1",
                        "KookAI",
                        image_paths=[img_path],
                    )


if __name__ == "__main__":
    unittest.main()
