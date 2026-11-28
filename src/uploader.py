"""YouTube Data API v3 Shorts uploader + thumbnail attacher."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload


def upload_short(
    *,
    youtube: Any,
    video_path: Path,
    thumbnail_path: Optional[Path],
    title: str,
    description: str,
    tags: list[str],
    privacy_status: str = "private",
) -> tuple[str, str]:
    """Upload MP4 Short to YouTube and attach custom thumbnail if allowed by channel."""
    merged_tags = list(dict.fromkeys(["Shorts", "YouTubeShorts", *tags]))[:20]
    clean_desc = description.strip()
    if "#shorts" not in clean_desc.lower():
        clean_desc = f"{clean_desc}\n\n#Shorts #YouTubeShorts #Trending".strip()
    body = {
        "snippet": {
            "title": title[:100],
            "description": clean_desc[:4500],
            "tags": merged_tags,
            "categoryId": "24",  # Entertainment
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _, response = request.next_chunk()

    video_id = response["id"]
    short_url = f"https://www.youtube.com/shorts/{video_id}"

    if thumbnail_path and thumbnail_path.exists():
        try:
            youtube.thumbnails().set(
                videoId=video_id,
                media_body=MediaFileUpload(str(thumbnail_path), mimetype="image/jpeg"),
            ).execute()
        except HttpError:
            # Channel may not have custom-thumbnail verification enabled yet; video upload still succeeded.
            pass

    return video_id, short_url
