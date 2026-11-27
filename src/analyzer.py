"""Clip selection & viral metadata generator using yt-dlp metadata/heatmap + Gemini."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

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
    cues: list[CueEvent] = field(default_factory=list)


def _ytdlp_base_args(cookies_file: Optional[Path]) -> list[str]:
    args = [sys.executable, "-m", "yt_dlp", "--no-warnings"]
    if cookies_file and cookies_file.exists():
        args.extend(["--cookies", str(cookies_file)])
    return args


def fetch_video_info_and_transcript(
    video_url: str,
    work_dir: Path,
    cookies_file: Optional[Path] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fetch yt-dlp info JSON (including Most Replayed heatmap) and best-effort captions."""
    info_prefix = work_dir / "source_info"

    # Step 1: Fetch info JSON & heatmap cleanly without hitting timedtext rate limits
    info_cmd = _ytdlp_base_args(cookies_file) + [
        "--skip-download",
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
    sub_cmd = _ytdlp_base_args(cookies_file) + [
        "--skip-download",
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
    duration_sec: int,
    target_clip_sec: int,
    info: dict[str, Any],
    transcript_lines: list[dict[str, Any]],
    available_memes: list[str],
    available_sfx: list[str],
) -> ClipPlan:
    """Use Gemini + YouTube Most Replayed heatmap + transcript to pick the best 30s clip."""
    peaks = _extract_heatmap_peaks(info)
    # Trim transcript to avoid exceeding context while keeping full coverage
    trimmed_transcript = transcript_lines[:600]

    prompt = f"""
You are a viral YouTube Shorts editor.
Source Video Title: {video_title}
Total Duration: {duration_sec} seconds
Target Clip Length: {target_clip_sec} seconds (must be between 24 and 35 seconds)

Most Replayed Heatmap Peaks (if available):
{json.dumps(peaks)}

Available Meme Sticker Names: {available_memes}
Available Funny SFX Names: {available_sfx}

Timestamped Transcript (start/end in seconds):
{json.dumps(trimmed_transcript, ensure_ascii=False)}

Task:
1. Pick the SINGLE most engaging, funny, shocking, or high-retention {target_clip_sec}-second clip from this video (stay within 0 to {duration_sec}).
2. Provide a punchy viral YouTube Shorts title (under 75 chars, include #Shorts).
3. Provide a short 2-line Hinglish/English description + 8 relevant hashtags.
4. Provide a 2-4 word bold THUMBNAIL HOOK text in English characters (e.g. "HE SAID WHAT?!").
5. Provide 2-3 meme sticker cues and 2-4 funny SFX cues using ONLY the available names above, with `offset_sec` relative to the clip start (between 1.0 and {target_clip_sec - 4}).

Return ONLY valid JSON matching this schema:
{{
  "start_sec": 120.0,
  "end_sec": 150.0,
  "short_title": "...",
  "description": "...",
  "tags": ["shorts", "podcast", "funny"],
  "thumbnail_hook": "NO WAY!!",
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
        title = f"{title[:65]} #Shorts"

    return ClipPlan(
        start_sec=round(start_sec, 2),
        end_sec=round(end_sec, 2),
        short_title=title[:100],
        description=str(data.get("description", "")).strip(),
        tags=[re.sub(r"[^a-zA-Z0-9_ ]", "", str(t)) for t in data.get("tags", [])][:15],
        thumbnail_hook=str(data.get("thumbnail_hook", "WAIT FOR IT")).upper()[:32],
        cues=cues,
    )
