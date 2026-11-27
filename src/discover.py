"""Discover trending and high-view long YouTube videos while avoiding repeats."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

from src.config import Settings

ISO_DURATION_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")


@dataclass
class CandidateVideo:
    video_id: str
    title: str
    channel_title: str
    duration_sec: int
    view_count: int
    url: str


def parse_iso8601_duration(duration_str: str) -> int:
    match = ISO_DURATION_RE.match(duration_str or "")
    if not match:
        return 0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    return hours * 3600 + minutes * 60 + seconds


def build_youtube_client(settings: Settings) -> Any:
    """Build authenticated YouTube Data API v3 client using OAuth refresh token."""
    scopes = [
        "https://www.googleapis.com/auth/youtube.readonly",
        "https://www.googleapis.com/auth/youtube.upload",
        "https://www.googleapis.com/auth/youtube.force-ssl",
    ]
    cid = settings.youtube_client_id
    csec = settings.youtube_client_secret
    rtok = settings.youtube_refresh_token
    print(
        f"OAuth check: cid_len={len(cid)} csec_len={len(csec)} rtok_len={len(rtok)} "
        f"cid_ok={cid.endswith('.apps.googleusercontent.com')} rtok_ok={rtok.startswith('1//')}",
        flush=True,
    )

    creds = Credentials(
        token=None,
        refresh_token=rtok,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=cid,
        client_secret=csec,
        scopes=scopes,
    )
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            creds.refresh(Request())
            return build("youtube", "v3", credentials=creds)
        except Exception as exc:
            last_exc = exc
            # Fallback to direct token POST (without scope/reauth headers) in case google-auth hits internal_failure
            try:
                resp = requests.post(
                    "https://oauth2.googleapis.com/token",
                    data={
                        "client_id": cid,
                        "client_secret": csec,
                        "refresh_token": rtok,
                        "grant_type": "refresh_token",
                    },
                    timeout=20,
                )
                if resp.status_code == 200:
                    token_data = resp.json()
                    direct_creds = Credentials(
                        token=token_data["access_token"],
                        refresh_token=rtok,
                        token_uri="https://oauth2.googleapis.com/token",
                        client_id=cid,
                        client_secret=csec,
                        scopes=scopes,
                    )
                    return build("youtube", "v3", credentials=direct_creds)
                print(f"Direct OAuth attempt {attempt} ({resp.status_code}): {resp.text}", flush=True)
            except Exception as direct_exc:
                print(f"Direct OAuth attempt {attempt} exception: {direct_exc}", flush=True)
            if attempt < 3:
                time.sleep(3 * attempt)
    assert last_exc is not None
    raise last_exc


def _fetch_video_details(youtube: Any, video_ids: list[str]) -> list[CandidateVideo]:
    if not video_ids:
        return []
    candidates: list[CandidateVideo] = []
    # YouTube videos.list accepts up to 50 IDs per call
    for idx in range(0, len(video_ids), 50):
        batch = video_ids[idx : idx + 50]
        resp = youtube.videos().list(part="snippet,contentDetails,statistics", id=",".join(batch)).execute()
        for item in resp.get("items", []):
            vid = item["id"]
            snippet = item.get("snippet", {})
            duration_sec = parse_iso8601_duration(item.get("contentDetails", {}).get("duration", ""))
            view_count = int(item.get("statistics", {}).get("viewCount", 0))
            candidates.append(
                CandidateVideo(
                    video_id=vid,
                    title=snippet.get("title", ""),
                    channel_title=snippet.get("channelTitle", ""),
                    duration_sec=duration_sec,
                    view_count=view_count,
                    url=f"https://www.youtube.com/watch?v={vid}",
                )
            )
    return candidates


def discover_candidate_videos(
    youtube: Any,
    settings: Settings,
    used_video_ids: set[str],
) -> list[CandidateVideo]:
    """Find top trending/high-view long videos not yet present in Used_Videos."""
    discovered_ids: list[str] = []

    # 1. Target specific high-view channels if configured in Google Sheet
    for channel_id in settings.target_channel_ids:
        resp = (
            youtube.search()
            .list(
                part="id",
                channelId=channel_id,
                type="video",
                videoDuration="long",
                order="viewCount",
                maxResults=15,
            )
            .execute()
        )
        for item in resp.get("items", []):
            vid = item.get("id", {}).get("videoId")
            if vid and vid not in used_video_ids and vid not in discovered_ids:
                discovered_ids.append(vid)

    # 2. Search queries from Google Sheet (podcasts, gaming, etc.) ordered by viewCount
    for query in settings.search_queries:
        resp = (
            youtube.search()
            .list(
                part="id",
                q=query,
                type="video",
                order="viewCount",
                regionCode=settings.region_code,
                maxResults=15,
            )
            .execute()
        )
        for item in resp.get("items", []):
            vid = item.get("id", {}).get("videoId")
            if vid and vid not in used_video_ids and vid not in discovered_ids:
                discovered_ids.append(vid)

    # 3. Also pull current trending chart (mostPopular) for Gaming / Entertainment / Podcasts
    for category_id in ("20", "24", "22"):  # Gaming, Entertainment, People & Blogs
        try:
            resp = (
                youtube.videos()
                .list(
                    part="id",
                    chart="mostPopular",
                    regionCode=settings.region_code,
                    videoCategoryId=category_id,
                    maxResults=15,
                )
                .execute()
            )
            for item in resp.get("items", []):
                vid = item.get("id")
                if vid and vid not in used_video_ids and vid not in discovered_ids:
                    discovered_ids.append(vid)
        except Exception:
            continue

    detailed = _fetch_video_details(youtube, discovered_ids)
    filtered = [
        c
        for c in detailed
        if c.video_id not in used_video_ids
        and c.duration_sec >= settings.min_source_duration_sec
        and c.view_count >= settings.min_view_count
    ]
    # Rank by highest views first
    filtered.sort(key=lambda c: c.view_count, reverse=True)
    return filtered
