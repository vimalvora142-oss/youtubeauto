"""One-time helper to generate YOUTUBE_REFRESH_TOKEN on your PC for 24/7 cloud uploads."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dotenv import set_key
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = [
    "https://www.googleapis.com/auth/youtube",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
]


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/get_youtube_token.py path/to/client_secret.json", flush=True)
        sys.exit(1)

    secret_path = Path(sys.argv[1])
    flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), SCOPES)
    creds = flow.run_local_server(
        host="localhost",
        port=8085,
        prompt="consent",
        access_type="offline",
        open_browser=True,
    )

    raw = json.loads(secret_path.read_text(encoding="utf-8"))
    info = raw.get("installed") or raw.get("web") or {}
    client_id = info.get("client_id", "")
    client_secret = info.get("client_secret", "")
    refresh_token = creds.refresh_token or ""

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        set_key(str(env_path), "YOUTUBE_CLIENT_ID", client_id)
        set_key(str(env_path), "YOUTUBE_CLIENT_SECRET", client_secret)
        set_key(str(env_path), "YOUTUBE_REFRESH_TOKEN", refresh_token)
        print("Saved YouTube OAuth credentials to .env successfully!", flush=True)
    else:
        print("Saved token complete; .env not found.", flush=True)


if __name__ == "__main__":
    main()
