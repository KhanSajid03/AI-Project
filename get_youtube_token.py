"""One-time helper: sign in to YouTube and print a refresh token for the upload job.

1. In Google Cloud, create an OAuth client of type "Desktop app" and download its
   JSON as client_secret.json next to this file (it is a secret: don't commit it).
2. pip install google-auth-oauthlib
3. python get_youtube_token.py
4. Sign in with the account that owns the channel. Add the printed values to
   .env and as GitHub secrets: YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET (from the
   JSON file) and YOUTUBE_REFRESH_TOKEN.

Set the OAuth consent screen's publishing status to "In production": while it is
in "Testing", Google expires refresh tokens after 7 days.
"""

from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow


SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
CLIENT_SECRET_FILE = Path(__file__).resolve().with_name("client_secret.json")


def main() -> None:
    flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRET_FILE), SCOPES)
    credentials = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    if not credentials.refresh_token:
        raise SystemExit("Google did not return a refresh token; run this again.")
    print("\nAdd these values to .env and to your GitHub repository secrets:\n")
    print(f"YOUTUBE_CLIENT_ID={credentials.client_id}")
    print("YOUTUBE_CLIENT_SECRET=<the client_secret value in client_secret.json>")
    print(f"YOUTUBE_REFRESH_TOKEN={credentials.refresh_token}")


if __name__ == "__main__":
    main()
