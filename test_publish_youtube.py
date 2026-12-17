import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from publish_youtube import build_video_resource, main, publish


METADATA = {
    "title": "Top stories #Shorts",
    "description": "This newscast was written and voiced by AI.",
    "tags": ["news"],
    "categoryId": "25",
}


def response(body: dict, headers: dict | None = None):
    reply = BytesIO(json.dumps(body).encode())
    reply.headers = headers or {}
    return reply


class PublishTests(unittest.TestCase):
    def test_resource_declares_synthetic_media(self) -> None:
        resource = build_video_resource(METADATA, "public")

        self.assertTrue(resource["status"]["containsSyntheticMedia"])
        self.assertFalse(resource["status"]["selfDeclaredMadeForKids"])
        self.assertEqual(resource["status"]["privacyStatus"], "public")
        self.assertEqual(resource["snippet"]["title"], "Top stories #Shorts")

    def test_refreshes_token_starts_resumable_upload_and_sends_video(self) -> None:
        start = MagicMock()
        start.__enter__.return_value.headers = {"Location": "https://upload.example/session"}
        replies = [
            response({"access_token": "access-123"}),
            start,
            response({"id": "vid42", "status": {"privacyStatus": "private"}}),
        ]
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "newscast.mp4").write_bytes(b"fake-mp4")
            (folder / "metadata.json").write_text(json.dumps(METADATA), encoding="utf-8")
            with patch("publish_youtube.urllib.request.urlopen", side_effect=replies) as urlopen:
                video = publish(folder, "public", ("cid", "secret", "refresh"))

        self.assertEqual(video["id"], "vid42")
        token_request, start_request, upload_request = (
            call.args[0] for call in urlopen.call_args_list
        )
        self.assertEqual(token_request.full_url, "https://oauth2.googleapis.com/token")
        self.assertIn(b"grant_type=refresh_token", token_request.data)
        self.assertIn("uploadType=resumable", start_request.full_url)
        self.assertEqual(start_request.get_header("Authorization"), "Bearer access-123")
        self.assertEqual(start_request.get_header("X-upload-content-length"), "8")
        self.assertTrue(json.loads(start_request.data)["status"]["containsSyntheticMedia"])
        self.assertEqual(upload_request.full_url, "https://upload.example/session")
        self.assertEqual(upload_request.get_method(), "PUT")
        self.assertEqual(upload_request.data, b"fake-mp4")

    def test_main_requires_credentials(self) -> None:
        with (
            patch.dict("publish_youtube.environ", {}, clear=True),
            patch("publish_youtube.load_env_file"),
            patch("sys.stderr"),
        ):
            self.assertEqual(main(["newscast"]), 1)


if __name__ == "__main__":
    unittest.main()
