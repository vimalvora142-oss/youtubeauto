"""Clip selection & viral SEO metadata generator using yt-dlp metadata/heatmap + Gemini."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from src.config import build_ytdlp_base_args
from src.gemini_utils import generate_json_with_fallback


@dataclass
class CueEvent:
    offset_sec: float
    kind: str  # "meme" or "sfx"
    name: str  # e.g. "shocked", "boom", "pop"


@dataclass
class ClipPlan:
    start_sec: float
    end_sec: float
    short_title: str
    description: str
    tags: list[str]
    thumbnail_hook: str
    top_hook: str = ""
    cues: list[CueEvent] = field(default_factory=list)


def fetch_video_info_and_transcript(
    video_url: str,
    work_dir: Path,
    cookies_file: Optional[Path] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fetch yt-dlp info JSON (including Most Replayed heatmap) and best-effort captions."""
    info_prefix = work_dir / "source_info"

    # Step 1: Fetch info JSON & heatmap cleanly without hitting timedtext rate limits
    info_cmd = build_ytdlp_base_args(cookies_file) + [
        "--skip-download",
        "--ignore-no-formats-error",
        "--write-info-json",
        "-o",
        str(info_prefix),
        video_url,
    ]
    res = subprocess.run(info_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "").strip()[-350:]
        raise RuntimeError(f"yt-dlp info failed ({res.returncode}): {err_tail}")

    info_json_path = Path(f"{info_prefix}.info.json")
    info = json.loads(info_json_path.read_text(encoding="utf-8"))

    # Step 2: Best-effort subtitle fetch (do not fail if timedtext returns 429)
    sub_cmd = build_ytdlp_base_args(cookies_file) + [
        "--skip-download",
        "--ignore-no-formats-error",
        "--ignore-errors",
        "--sleep-subtitles",
        "2",
        "--write-auto-subs",
        "--write-subs",
        "--sub-langs",
        "en,hi",
        "--sub-format",
        "json3",
        "-o",
        str(info_prefix),
        video_url,
    ]
    subprocess.run(sub_cmd, check=False)

    # Parse first available json3 subtitle track into compact timestamped snippets
    transcript_lines: list[dict[str, Any]] = []
    sub_files = sorted(work_dir.glob("source_info*.json3"))
    if sub_files:
        sub_data = json.loads(sub_files[0].read_text(encoding="utf-8"))
        for ev in sub_data.get("events", []):
            segs = ev.get("segs")
            if not segs:
                continue
            text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
            if not text:
                continue
            start_s = round(ev.get("tStartMs", 0) / 1000.0, 2)
            dur_s = round(ev.get("dDurationMs", 0) / 1000.0, 2)
            transcript_lines.append({"start": start_s, "end": round(start_s + dur_s, 2), "text": text})

    return info, transcript_lines


def _extract_heatmap_peaks(info: dict[str, Any], top_n: int = 5) -> list[dict[str, float]]:
    heatmap = info.get("heatmap") or []
    if not heatmap:
        return []
    ranked = sorted(heatmap, key=lambda h: float(h.get("value", 0)), reverse=True)
    return [
        {
            "start_time": round(float(h.get("start_time", 0)), 1),
            "end_time": round(float(h.get("end_time", 0)), 1),
            "score": round(float(h.get("value", 0)), 3),
        }
        for h in ranked[:top_n]
    ]


def plan_viral_clip(
    *,
    gemini_api_key: str,
    video_title: str,
    channel_title: str = "",
    niche_focus: str = "Tech, AI & Science Facts",
    duration_sec: int,
    target_clip_sec: int,
    info: dict[str, Any],
    transcript_lines: list[dict[str, Any]],
    available_memes: list[str],
    available_sfx: list[str],
) -> ClipPlan:
    """Use Gemini + YouTube Most Replayed heatmap + transcript to pick the best viral Short clip."""
    peaks = _extract_heatmap_peaks(info)
    # Trim transcript to avoid exceeding context while keeping broad coverage
    trimmed_transcript = transcript_lines[:650]

    prompt = f"""
You are a top 0.1% viral YouTube Shorts producer specializing strictly in: {niche_focus}.
Source Video Title: {video_title}
Source Channel: {channel_title or "Unknown Creator"}
Total Duration: {duration_sec} seconds
Target Clip Length: {target_clip_sec} seconds (must be between 24 and 38 seconds)

Most Replayed Heatmap Peaks (if available):
{json.dumps(peaks)}

Available Meme Sticker Names: {available_memes}
Available Funny SFX Names: {available_sfx}

Timestamped Transcript (start/end in seconds):
{json.dumps(trimmed_transcript, ensure_ascii=False)}

Task:
1. Pick the SINGLE highest-retention, mind-blowing {target_clip_sec}-second insight, experiment, AI breakthrough, or science fact clip from this video (within 0 to {duration_sec}).
   - Skip sponsor segments, channel intros, and "like/subscribe" fluff.
   - The FIRST 2 SECONDS MUST contain an immediate curiosity hook or shocking fact.
   - End cleanly right after the punchline or key takeaway (never cut mid-sentence).
2. Provide `short_title`: A high-CTR curiosity-gap title for {niche_focus} viewers (under 75 chars, natural Hinglish/English, include #Shorts).
3. Provide `description`: A pro YouTube-manager quality description containing:
   - Hook line summarizing the mind-blowing discovery/tech insight.
   - 2 crisp bullet takeaways (with relevant emojis like ⚡, 🤖, 🚀) + 1 engaging question to boost comments.
   - Subscribe line: "🔔 Follow for 2 daily Tech, AI & Science Shorts!"
   - Credit line: "Credit / Source: {video_title} ({channel_title or 'Creator'})"
   - 10-12 highly relevant niche hashtags (#Shorts #YouTubeShorts #AI #Tech #ScienceFacts #FutureTech plus topic-specific hashtags).
4. Provide `tags`: 15-18 targeted SEO keywords/phrases strictly relevant to {niche_focus}, the topic, and Indian/global tech-curious Shorts viewers.
5. Provide `thumbnail_hook`: 2-4 bold English words (e.g. "HE EXPOSED IT!!").
6. Provide `top_hook`: 3-6 punchy words in English/Hinglish (e.g. "PODCAST KA SABSE BADA SACH") for the top on-screen hook badge during the first 3.5 seconds.
7. Provide 2-3 meme sticker cues and 2-4 SFX cues using ONLY the available names above, with `offset_sec` relative to clip start (between 1.2 and {target_clip_sec - 4}).

Return ONLY valid JSON matching this schema:
{{
  "start_sec": 120.0,
  "end_sec": 150.0,
  "short_title": "...",
  "description": "...",
  "tags": ["shorts", "podcast", "trending"],
  "thumbnail_hook": "NO WAY!!",
  "top_hook": "WAIT FOR THE END",
  "cues": [
    {{"offset_sec": 4.5, "kind": "sfx", "name": "pop"}},
    {{"offset_sec": 12.0, "kind": "meme", "name": "shocked"}},
    {{"offset_sec": 12.0, "kind": "sfx", "name": "boom"}}
  ]
}}
"""
    raw = generate_json_with_fallback(gemini_api_key, prompt)
    data = json.loads(raw)

    start_sec = max(0.0, float(data.get("start_sec", 0.0)))
    end_sec = float(data.get("end_sec", start_sec + target_clip_sec))
    if end_sec - start_sec < 15 or end_sec - start_sec > 58:
        end_sec = min(float(duration_sec), start_sec + target_clip_sec)
    if end_sec > duration_sec:
        end_sec = float(duration_sec)
        start_sec = max(0.0, end_sec - target_clip_sec)

    clip_len = end_sec - start_sec
    cues: list[CueEvent] = []
    for c in data.get("cues", []):
        offset = float(c.get("offset_sec", 0))
        kind = str(c.get("kind", "")).lower()
        name = str(c.get("name", "")).lower()
        if 0.5 <= offset <= max(1.0, clip_len - 3.5) and kind in {"meme", "sfx"}:
            cues.append(CueEvent(offset_sec=offset, kind=kind, name=name))

    title = str(data.get("short_title", video_title[:65])).strip()
    if "#shorts" not in title.lower():
        title = f"{title[:88]} #Shorts"

    thumb_hook = str(data.get("thumbnail_hook", "WAIT FOR IT")).strip().upper()[:32]
    top_hook = str(data.get("top_hook", thumb_hook)).strip().upper()[:44]

    return ClipPlan(
        start_sec=round(start_sec, 2),
        end_sec=round(end_sec, 2),
        short_title=title[:100],
        description=str(data.get("description", "")).strip(),
        tags=[re.sub(r"[^a-zA-Z0-9_ ]", "", str(t)).strip() for t in data.get("tags", []) if str(t).strip()][:20],
        thumbnail_hook=thumb_hook,
        top_hook=top_hook,
        cues=cues,
    )
