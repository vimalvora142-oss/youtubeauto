"""Discover latest, highest-velocity trending long YouTube videos locked to a single niche."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

from src.config import Settings

ISO_DURATION_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")

OFF_NICHE_BLOCKLIST = (
    "gta 5",
    "gta5",
    "gta 6",
    "gta vi",
    "grand theft auto",
    "gameplay",
    "free fire",
    "bgmi",
    "pubg",
    "minecraft",
    "granny",
    "full episode",
    "tv serial",
    "dangal tv",
    "brahmachari",
    "natak",
    "official trailer",
    "teaser",
    "music video",
    "lyrical video",
    "bhojpuri",
    "roast video",
    "daily vlog",
)

TECH_AI_SCIENCE_TERMS = (
    "ai",
    "artificial intelligence",
    "chatgpt",
    "openai",
    "gemini",
    "claude",
    "llm",
    "machine learning",
    "deep learning",
    "tech",
    "technology",
    "science",
    "scientific",
    "space",
    "nasa",
    "isro",
    "universe",
    "galaxy",
    "black hole",
    "quantum",
    "robot",
    "robotics",
    "automation",
    "gadget",
    "gadgets",
    "smartphone",
    "iphone",
    "android",
    "computer",
    "laptop",
    "nvidia",
    "gpu",
    "cpu",
    "chip",
    "semiconductor",
    "software",
    "coding",
    "programming",
    "cyber",
    "cybersecurity",
    "hack",
    "satellite",
    "rocket",
    "spacex",
    "tesla",
    "elon musk",
    "ev",
    "electric car",
    "battery",
    "invention",
    "discovery",
    "experiment",
    "physics",
    "chemistry",
    "biology",
    "brain",
    "neuroscience",
    "dna",
    "future",
    "futuristic",
    "vr",
    "ar",
    "metaverse",
)

TECH_TERM_PATTERNS = tuple(
    re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE) for term in TECH_AI_SCIENCE_TERMS
)


@dataclass
class CandidateVideo:
    video_id: str
    title: str
    channel_title: str
    duration_sec: int
    view_count: int
    url: str
    published_at: str = ""
    age_hours: float = 24.0
    trending_score: float = 0.0
    category_id: str = ""


def parse_iso8601_duration(duration_str: str) -> int:
    match = ISO_DURATION_RE.match(duration_str or "")
    if not match:
        return 0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    return hours * 3600 + minutes * 60 + seconds


def compute_age_hours(published_at: str, now_utc: datetime | None = None) -> float:
    """Return age in hours from ISO-8601 timestamp (minimum 1.0h to avoid div-by-zero)."""
    if not published_at:
        return 24.0 * 30.0
    try:
        dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        ref = now_utc or datetime.now(timezone.utc)
        hours = (ref - dt).total_seconds() / 3600.0
        return max(1.0, hours)
    except Exception:
        return 24.0 * 30.0


def compute_trending_score(
    view_count: int,
    age_hours: float,
    is_most_popular: bool = False,
    is_hindi_hinglish: bool = False,
) -> float:
    """Rank freshly uploaded, rapidly growing niche videos (boosting Hindi/Hinglish fit)."""
    velocity = view_count / (max(age_hours, 1.0) ** 0.72)
    score = velocity * (1.5 if is_most_popular else 1.0)
    if is_hindi_hinglish:
        score *= 2.5
    return score


HINGLISH_HINTS_RE = re.compile(
    r"[\u0900-\u097F]|\b(?:hindi|kaise|kya|kyun|kyu|aaj|duniya|sach|rahasya|jaaniye|jante|bharat|india|gyan|samjho|dekho|karein|banaye|seekho)\b",
    re.IGNORECASE,
)


def is_hindi_hinglish_video(
    *,
    title: str,
    description: str = "",
    default_audio_language: str = "",
    default_language: str = "",
) -> bool:
    """Detect whether a video is spoken in Hindi/Hinglish for Indian Shorts audience fit."""
    if default_audio_language.lower().startswith("hi") or default_language.lower().startswith("hi"):
        return True
    sample = f"{title} {description[:250]}"
    return bool(HINGLISH_HINTS_RE.search(sample))


def is_on_niche_video(
    *,
    title: str,
    description: str = "",
    tags: list[str] | None = None,
    category_id: str = "",
    niche_focus: str = "Tech, AI & Science Facts",
    search_queries: list[str] | None = None,
) -> bool:
    """Strictly verify a video belongs to the single target niche and reject off-niche content."""
    combined = " ".join([title, description[:400], *(tags or [])]).lower()

    # Reject obvious off-niche entertainment, serials, gaming livestreams, trailers, or Shorts
    if "#shorts" in title.lower():
        return False
    if any(bad in combined for bad in OFF_NICHE_BLOCKLIST):
        return False

    # If user customized niche_focus away from Tech/AI/Science, match against their niche + queries
    niche_lower = niche_focus.lower()
    is_tech_niche = any(k in niche_lower for k in ("tech", "ai", "science"))
    if is_tech_niche:
        # Category 28 is Science & Technology; also require at least 1 Tech/AI/Science keyword in title/meta
        has_tech_keyword = any(pat.search(combined) for pat in TECH_TERM_PATTERNS)
        return has_tech_keyword and (category_id in {"28", "27", "22", "24", ""} or category_id == "28")

    custom_terms = {
        tok
        for text in [niche_focus, *(search_queries or [])]
        for tok in re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
        if tok not in {"hindi", "english", "facts", "latest", "trending", "explained", "videos"}
    }
    if not custom_terms:
        return True
    return any(re.search(rf"\b{re.escape(t)}\b", combined) for t in custom_terms)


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


def _fetch_video_details(
    youtube: Any,
    video_ids: list[str],
    trending_ids: set[str],
    settings: Settings,
) -> list[CandidateVideo]:
    if not video_ids:
        return []
    now_utc = datetime.now(timezone.utc)
    candidates: list[CandidateVideo] = []
    for idx in range(0, len(video_ids), 50):
        batch = video_ids[idx : idx + 50]
        resp = youtube.videos().list(part="snippet,contentDetails,statistics", id=",".join(batch)).execute()
        for item in resp.get("items", []):
            vid = item["id"]
            snippet = item.get("snippet", {})
            if snippet.get("liveBroadcastContent", "none") != "none":
                continue

            title = snippet.get("title", "")
            category_id = str(snippet.get("categoryId", ""))
            if not is_on_niche_video(
                title=title,
                description=snippet.get("description", ""),
                tags=snippet.get("tags", []),
                category_id=category_id,
                niche_focus=settings.niche_focus,
                search_queries=settings.search_queries,
            ):
                continue

            duration_sec = parse_iso8601_duration(item.get("contentDetails", {}).get("duration", ""))
            view_count = int(item.get("statistics", {}).get("viewCount", 0))
            published_at = snippet.get("publishedAt", "")
            age_hours = compute_age_hours(published_at, now_utc)
            hi_fit = (
                is_hindi_hinglish_video(
                    title=title,
                    description=snippet.get("description", ""),
                    default_audio_language=snippet.get("defaultAudioLanguage", ""),
                    default_language=snippet.get("defaultLanguage", ""),
                )
                if settings.prefer_hindi_hinglish
                else False
            )
            score = compute_trending_score(
                view_count,
                age_hours,
                is_most_popular=(vid in trending_ids),
                is_hindi_hinglish=hi_fit,
            )
            candidates.append(
                CandidateVideo(
                    video_id=vid,
                    title=title,
                    channel_title=snippet.get("channelTitle", ""),
                    duration_sec=duration_sec,
                    view_count=view_count,
                    url=f"https://www.youtube.com/watch?v={vid}",
                    published_at=published_at,
                    age_hours=age_hours,
                    trending_score=score,
                    category_id=category_id,
                )
            )
    return candidates


def discover_candidate_videos(
    youtube: Any,
    settings: Settings,
    used_video_ids: set[str],
) -> list[CandidateVideo]:
    """Find latest, highest-velocity trending videos strictly inside the channel's single niche."""
    discovered_ids: list[str] = []
    trending_ids: set[str] = set()
    now_utc = datetime.now(timezone.utc)
    published_after_window = (now_utc - timedelta(days=settings.max_video_age_days)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    published_after_fresh = (now_utc - timedelta(hours=72)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _add_vid(vid: str | None, *, is_trending: bool = False) -> None:
        if not vid or vid in used_video_ids:
            return
        if is_trending:
            trending_ids.add(vid)
        if vid not in discovered_ids:
            discovered_ids.append(vid)

    # 1. Science & Technology Trending chart (categoryId="28") only when in Tech/AI/Science niche
    if any(k in settings.niche_focus.lower() for k in ("tech", "ai", "science")):
        try:
            resp = (
                youtube.videos()
                .list(
                    part="id",
                    chart="mostPopular",
                    regionCode=settings.region_code,
                    videoCategoryId="28",
                    maxResults=25,
                )
                .execute()
            )
            for item in resp.get("items", []):
                _add_vid(item.get("id"), is_trending=True)
        except Exception:
            pass

    # 2. Target specific niche channels if configured in Google Sheet (latest uploads first)
    for channel_id in settings.target_channel_ids:
        try:
            resp = (
                youtube.search()
                .list(
                    part="id",
                    channelId=channel_id,
                    type="video",
                    order="date",
                    maxResults=15,
                )
                .execute()
            )
            for item in resp.get("items", []):
                _add_vid(item.get("id", {}).get("videoId"))
        except Exception:
            continue

    # 3. Niche-locked recent search queries (last N days by viewCount + last 72h fresh)
    for query in settings.search_queries:
        for after_ts, order_by in (
            (published_after_window, "viewCount"),
            (published_after_fresh, "relevance"),
        ):
            try:
                search_kwargs: dict[str, Any] = {
                    "part": "id",
                    "q": query,
                    "type": "video",
                    "order": order_by,
                    "publishedAfter": after_ts,
                    "regionCode": settings.region_code,
                    "maxResults": 15,
                }
                if settings.prefer_hindi_hinglish:
                    search_kwargs["relevanceLanguage"] = "hi"
                resp = youtube.search().list(**search_kwargs).execute()
                for item in resp.get("items", []):
                    _add_vid(item.get("id", {}).get("videoId"))
            except Exception:
                continue

    detailed = _fetch_video_details(youtube, discovered_ids, trending_ids, settings)
    eligible = [
        c
        for c in detailed
        if c.video_id not in used_video_ids
        and c.duration_sec >= settings.min_source_duration_sec
        and c.view_count >= settings.min_view_count
    ]

    # Graceful view floor fallback for brand-new (<7d) niche videos if strict min_view_count returns 0
    if not eligible and settings.min_view_count > 10000:
        eligible = [
            c
            for c in detailed
            if c.video_id not in used_video_ids
            and c.duration_sec >= settings.min_source_duration_sec
            and c.view_count >= 10000
        ]

    max_age_hours = settings.max_video_age_days * 24.0
    fresh_only = [c for c in eligible if c.age_hours <= max_age_hours]
    ranked = fresh_only if fresh_only else eligible
    ranked.sort(key=lambda c: c.trending_score, reverse=True)
    return ranked
