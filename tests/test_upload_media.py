"""Tests for /api/upload-media collision safety on rapid multi-image uploads."""

import os
import tempfile
import unittest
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
