import os
import tempfile
import unittest
import urllib.parse

from unittest import mock

from main import (
    extract_tunnel_public_url,
    get_tunnel_block_page,
    is_allowed_media_path,
    is_tunnel_allowed_path,
    is_tunnel_host,
    resolve_tunnel_command,
    rewrite_local_media_links,
)


class TunnelAccessPolicyTests(unittest.TestCase):
    def test_tunnel_host_detection(self):
        self.assertTrue(is_tunnel_host("example.trycloudflare.com"))
        self.assertTrue(is_tunnel_host("example.trycloudflare.com:443"))
        self.assertFalse(is_tunnel_host("localhost:8080"))
        self.assertFalse(is_tunnel_host("127.0.0.1:8080"))

    def test_tunnel_allows_only_mobile_api_paths(self):
        allowed_paths = [
            "/api/pair",
            "/api/models",
            "/api/projects",
            "/api/harness/profiles",
            "/api/chat-history",
            "/api/chat",
            "/api/chat-tasks",
            "/api/chat-tasks/cancel",
            "/api/upload-media",
            "/api/usage-limits",
            "/api/media",
            "/api/media/generated-video.mp4",
            "/api/conversation/abc123",
            "/api/chat-tasks/task123",
            "/api/chat-tasks/task123/cancel",
        ]
        for path in allowed_paths:
            with self.subTest(path=path):
                self.assertTrue(is_tunnel_allowed_path(path))

        blocked_paths = [
            "/",
            "/index.html",
            "/script.js",
            "/style.css",
            "/pair.html",
            "/api/pairing-code",
            "/api/admin/status",
            "/api/harness/profiles/prof_work/connect",
        ]
        for path in blocked_paths:
            with self.subTest(path=path):
                self.assertFalse(is_tunnel_allowed_path(path))

    def test_resolve_tunnel_command_prefers_cloudflared_and_uses_noninteractive_npx_fallback(self):
        with mock.patch("main.shutil.which", return_value=r"C:\Program Files (x86)\cloudflared\cloudflared.exe"):
            cmd, use_shell = resolve_tunnel_command()
            self.assertEqual(
                cmd,
                [r"C:\Program Files (x86)\cloudflared\cloudflared.exe", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8080"],
            )
            self.assertFalse(use_shell)

        with (
            mock.patch("main.shutil.which", return_value=None),
            mock.patch("main.os.path.isfile", return_value=False),
        ):
            cmd, _ = resolve_tunnel_command()
            self.assertEqual(
                cmd,
                ["npx", "--yes", "wrangler", "tunnel", "quick-start", "http://127.0.0.1:8080"],
            )

    def test_extract_tunnel_public_url_handles_ansi_and_ignores_bare_domain(self):
        self.assertIsNone(
            extract_tunnel_public_url("2026-11-11 INF Requesting new quick Tunnel on trycloudflare.com...")
        )
        self.assertEqual(
            extract_tunnel_public_url(
                "2026-11-11 INF |  \x1b[4mhttps://heath-elevation-deck-swim.trycloudflare.com\x1b[0m  |"
            ),
            "https://heath-elevation-deck-swim.trycloudflare.com",
        )

    def test_block_page_is_silent_icon_only(self):
        body = get_tunnel_block_page()
        self.assertIn('data:image/png;base64', body)
        self.assertIn('<img ', body)
        self.assertNotIn('KookAI web client', body)
        self.assertNotIn('localhost', body.lower())
        self.assertNotIn('mobile app', body.lower())
        self.assertNotIn('cloudflare', body.lower())

    def test_media_path_is_limited_to_local_allowed_roots(self):
        self.assertIsNotNone(is_allowed_media_path("static/favicon.png"))
        self.assertIsNone(is_allowed_media_path("/etc/passwd"))

    def test_local_markdown_media_links_use_authenticated_media_endpoint(self):
        absolute_path = is_allowed_media_path("static/favicon.png")
        self.assertIsNotNone(absolute_path)

        rewritten = rewrite_local_media_links(
            f"![Generated image]({absolute_path})\n[Open image](<{absolute_path}>)"
        )

        expected_path = urllib.parse.quote(absolute_path, safe="")
        expected_prefix = f"/api/media/favicon.png?path={expected_path}"
        self.assertEqual(rewritten.count(expected_prefix), 2)
        self.assertNotIn(absolute_path, rewritten)

    def test_local_video_file_uri_uses_authenticated_media_endpoint(self):
        with tempfile.NamedTemporaryFile(dir=os.getcwd(), suffix=".mp4") as video:
            absolute_path = os.path.realpath(video.name)
            rewritten = rewrite_local_media_links(
                f"![Generated video](file://{absolute_path})"
            )

        expected_path = urllib.parse.quote(absolute_path, safe="")
        self.assertEqual(
            rewritten,
            f"![Generated video](/api/media/{os.path.basename(absolute_path)}?path={expected_path})",
        )

    def test_saved_extensionless_media_link_is_upgraded(self):
        with tempfile.NamedTemporaryFile(dir=os.getcwd(), suffix=".mp4") as video:
            absolute_path = os.path.realpath(video.name)
            encoded_path = urllib.parse.quote(absolute_path, safe="")
            rewritten = rewrite_local_media_links(
                f"![Generated video](/api/media?path={encoded_path})"
            )

        self.assertEqual(
            rewritten,
            f"![Generated video](/api/media/{os.path.basename(absolute_path)}?path={encoded_path})",
        )

    def test_local_audio_file_uri_rewrites_and_serves_byte_ranges(self):
        from fastapi.testclient import TestClient
        import main as app_main

        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt " + (b"\x00" * 28)
        fd, temp_path = tempfile.mkstemp(dir=os.getcwd(), suffix=".wav")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(wav_bytes)
            absolute_path = os.path.realpath(temp_path)
            file_uri = app_main._to_local_file_uri(absolute_path)
            rewritten = rewrite_local_media_links(f"[realistic-car-demo.wav]({file_uri})")
            expected_path = urllib.parse.quote(absolute_path, safe="")
            expected_url = f"/api/media/{os.path.basename(absolute_path)}?path={expected_path}"
            self.assertEqual(rewritten, f"[realistic-car-demo.wav]({expected_url})")

            client = TestClient(app_main.app)
            with mock.patch("main.verify_authorization", return_value=True):
                full_resp = client.get(expected_url)
                self.assertEqual(full_resp.status_code, 200)
                self.assertTrue(full_resp.headers["content-type"].startswith("audio/wav"))
                self.assertEqual(full_resp.content, wav_bytes)

                range_resp = client.get(expected_url, headers={"Range": "bytes=0-15"})
                self.assertEqual(range_resp.status_code, 206)
                self.assertEqual(range_resp.headers.get("accept-ranges"), "bytes")
                self.assertEqual(range_resp.content, wav_bytes[:16])
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)



if __name__ == "__main__":
    unittest.main()
