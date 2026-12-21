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
