"""Upload a rendered newscast (newscast.mp4 + metadata.json) to YouTube.

Run by the "Publish newscast" workflow after the video has been reviewed:

    python publish_youtube.py newscast/ [--privacy public|unlisted|private]

Needs YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET and YOUTUBE_REFRESH_TOKEN
(get the refresh token once with get_youtube_token.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from os import environ
from pathlib import Path
from typing import Sequence
from urllib.parse import urlencode

from top_news import ENV_FILE, load_env_file


TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = (
    "https://www.googleapis.com/upload/youtube/v3/videos"
    "?uploadType=resumable&part=snippet,status"
)
PRIVACY_CHOICES = ("public", "unlisted", "private")


def json_request(request: urllib.request.Request, action: str, timeout: int = 60):
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response), response.headers
    except urllib.error.HTTPError as exc:
        detail = exc.read(2000).decode("utf-8", errors="replace")
        raise RuntimeError(f"Google returned HTTP {exc.code} while {action}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"could not reach Google while {action}: {exc.reason}") from exc
    except (TimeoutError, OSError) as exc:
        raise RuntimeError(f"could not complete the request while {action}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Google returned invalid JSON while {action}") from exc


def get_access_token(client_id: str, client_secret: str, refresh_token: str) -> str:
    request = urllib.request.Request(
        TOKEN_URL,
        data=urlencode(
            {
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            }
        ).encode(),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    payload, _ = json_request(request, "refreshing the access token")
    token = payload.get("access_token") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token:
        raise RuntimeError("Google did not return an access token")
    return token


def build_video_resource(metadata: dict, privacy: str) -> dict:
    return {
        "snippet": {
            "title": metadata["title"][:100],
            "description": metadata["description"][:5000],
            "tags": metadata.get("tags", []),
            "categoryId": metadata.get("categoryId", "25"),
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
            # YouTube's "altered or synthetic content" disclosure.
            "containsSyntheticMedia": True,
        },
    }


def start_upload(token: str, resource: dict, size: int) -> str:
    request = urllib.request.Request(
        UPLOAD_URL,
        data=json.dumps(resource).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": "video/mp4",
            "X-Upload-Content-Length": str(size),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            location = response.headers.get("Location")
    except urllib.error.HTTPError as exc:
        detail = exc.read(2000).decode("utf-8", errors="replace")
        raise RuntimeError(f"YouTube refused the upload (HTTP {exc.code}): {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"could not start the YouTube upload: {exc}") from exc
    if not location:
        raise RuntimeError("YouTube did not return an upload URL")
    return location


def upload_video(token: str, upload_url: str, video: bytes) -> dict:
    request = urllib.request.Request(
        upload_url,
        data=video,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "video/mp4"},
        method="PUT",
    )
    payload, _ = json_request(request, "uploading the video", timeout=600)
    if not isinstance(payload, dict) or not payload.get("id"):
        raise RuntimeError("YouTube finished the upload without returning a video ID")
    return payload


def publish(newscast_dir: Path, privacy: str, credentials: tuple[str, str, str]) -> dict:
    video_path = newscast_dir / "newscast.mp4"
    metadata = json.loads((newscast_dir / "metadata.json").read_text(encoding="utf-8"))
    video = video_path.read_bytes()
    token = get_access_token(*credentials)
    upload_url = start_upload(token, build_video_resource(metadata, privacy), len(video))
    return upload_video(token, upload_url, video)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upload a reviewed newscast to YouTube.")
    parser.add_argument("newscast_dir", type=Path, help="folder with newscast.mp4 and metadata.json")
    parser.add_argument("--privacy", choices=PRIVACY_CHOICES, default="public")
    args = parser.parse_args(argv)

    load_env_file()
    names = ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN")
    values = tuple(environ.get(name, "").strip() for name in names)
    for name, value in zip(names, values):
        if not value:
            print(f"{name} is not set. Add it to {ENV_FILE} or the environment.", file=sys.stderr)
            return 1
    for filename in ("newscast.mp4", "metadata.json"):
        if not (args.newscast_dir / filename).is_file():
            print(f"{args.newscast_dir / filename} does not exist.", file=sys.stderr)
            return 1

    try:
        video = publish(args.newscast_dir, args.privacy, values)
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"Could not publish the newscast: {exc}", file=sys.stderr)
        return 1

    status = video.get("status", {}).get("privacyStatus", "unknown")
    print(f"Uploaded: https://www.youtube.com/shorts/{video['id']} (privacy: {status})")
    if status != args.privacy:
        print(
            f"YouTube set the video to '{status}' instead of '{args.privacy}'. API "
            "projects that haven't passed Google's YouTube API audit can only upload "
            "private videos; make it public in YouTube Studio.",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
