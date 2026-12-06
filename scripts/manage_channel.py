"""Channel management utility: wipe old off-niche videos & apply pro Tech/AI/Science branding."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from googleapiclient.http import MediaFileUpload

from src.config import BASE_DIR, Settings
from src.discover import build_youtube_client
from src.sheets import SheetManager

PRO_CHANNEL_DESCRIPTION = (
    "Welcome to India's sharpest hub for mind-blowing Tech, AI & Science Facts! 🚀\n\n"
    "Every single day (2 Shorts daily), we break down the biggest AI breakthroughs, "
    "future technologies, space mysteries, and viral scientific discoveries in crisp, "
    "high-energy Hinglish & English — zero fluff, pure value.\n\n"
    "📌 What you'll discover here:\n"
    "• Next-gen AI tools & automation tricks that save hours\n"
    "• Space, NASA, ISRO & universe secrets explained in 30 seconds\n"
    "• Future gadgets, robotics & mind-bending tech facts\n\n"
    "🔔 Subscribe now so you never miss the future before everyone else knows it!\n\n"
    "📩 Business / Collabs: Contact via channel email"
)

PRO_CHANNEL_KEYWORDS = (
    '"AI tools" "Artificial Intelligence" "Tech Facts" "Science Facts" '
    '"Future Technology" "Space Mystery" "NASA" "ISRO" "Tech News Hindi" '
    '"AI Breakthrough" "YouTube Shorts" "Amazing Facts" "Robotics" "ChatGPT"'
)


def list_channel_video_ids(youtube) -> tuple[str, str, list[tuple[str, str]]]:
    ch_resp = youtube.channels().list(part="id,snippet,contentDetails", mine=True).execute()
    items = ch_resp.get("items", [])
    if not items:
        raise RuntimeError("No YouTube channel found for the authenticated OAuth token.")
    ch = items[0]
    channel_id = ch["id"]
    channel_title = ch["snippet"]["title"]
    uploads_pid = ch["contentDetails"]["relatedPlaylists"]["uploads"]

    videos: list[tuple[str, str]] = []
    page_token = None
    while True:
        pl = (
            youtube.playlistItems()
            .list(part="snippet,contentDetails", playlistId=uploads_pid, maxResults=50, pageToken=page_token)
            .execute()
        )
        for it in pl.get("items", []):
            vid = it["contentDetails"]["videoId"]
            title = it["snippet"].get("title", "")
            videos.append((vid, title))
        page_token = pl.get("nextPageToken")
        if not page_token:
            break
    return channel_id, channel_title, videos


def delete_all_channel_videos(youtube, sheets: SheetManager | None = None) -> int:
    channel_id, channel_title, videos = list_channel_video_ids(youtube)
    print(f"Channel: {channel_title} ({channel_id}) | Found {len(videos)} videos.", flush=True)
    deleted = 0
    for vid, title in videos:
        youtube.videos().delete(id=vid).execute()
        print(f"Deleted: {vid} | {title}", flush=True)
        deleted += 1
    if sheets is not None:
        sheets.clear_used_videos_keep_header()
        sheets.log("INFO", f"Cleared {deleted} old videos from {channel_title} and reset Used_Videos.")
    return deleted


def update_channel_branding(youtube, banner_path: Path | None = None) -> None:
    ch_resp = youtube.channels().list(part="id,snippet,brandingSettings", mine=True).execute()
    items = ch_resp.get("items", [])
    if not items:
        raise RuntimeError("No channel found for authenticated account.")
    ch = items[0]
    channel_id = ch["id"]
    branding = ch.get("brandingSettings", {})
    channel_cfg = branding.get("channel", {})
    channel_cfg["description"] = PRO_CHANNEL_DESCRIPTION
    channel_cfg["keywords"] = PRO_CHANNEL_KEYWORDS
    channel_cfg["country"] = "IN"
    channel_cfg["defaultLanguage"] = "en"
    branding["channel"] = channel_cfg

    if banner_path and banner_path.exists():
        media = MediaFileUpload(str(banner_path), mimetype="image/png")
        banner_resp = youtube.channelBanners().insert(media_body=media).execute()
        banner_url = banner_resp.get("url", "")
        if banner_url:
            branding.setdefault("image", {})["bannerExternalUrl"] = banner_url
            print(f"Uploaded channel banner -> {banner_url}", flush=True)

    youtube.channels().update(
        part="brandingSettings",
        body={"id": channel_id, "brandingSettings": branding},
    ).execute()
    print(f"Updated channel branding settings (description, keywords, country=IN) for {channel_id}!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean old videos & update YouTube channel branding.")
    parser.add_argument("--delete-all-videos", action="store_true", help="Delete all existing videos on the channel")
    parser.add_argument("--reset-sheet", action="store_true", help="Clear Used_Videos sheet after deleting videos")
    parser.add_argument("--update-branding", action="store_true", help="Update description, keywords, and banner")
    parser.add_argument(
        "--banner",
        type=Path,
        default=BASE_DIR / "assets" / "branding" / "channel_banner.png",
        help="Path to 2560x1440 channel banner image",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    youtube = build_youtube_client(settings)
    sheets = SheetManager(settings.google_sheet_id, settings.service_account_info) if args.reset_sheet else None

    if args.delete_all_videos:
        delete_all_channel_videos(youtube, sheets=sheets)
    if args.update_branding:
        update_channel_branding(youtube, banner_path=args.banner if args.banner.exists() else None)


if __name__ == "__main__":
    main()
