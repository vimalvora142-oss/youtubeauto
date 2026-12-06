"""Central configuration loader from environment variables and Google Sheet Config tab."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
SFX_DIR = ASSETS_DIR / "sfx"
MEMES_DIR = ASSETS_DIR / "memes"
WORK_DIR = BASE_DIR / "work"


@dataclass
class Settings:
    google_sheet_id: str
    service_account_info: dict[str, Any]
    gemini_api_key: str
    youtube_client_id: str
    youtube_client_secret: str
    youtube_refresh_token: str
    giphy_api_key: str = ""
    youtube_cookies_txt: str = ""

    # Runtime settings (overridden by Google Sheet Config tab)
    niche_focus: str = "Tech, AI & Science Facts"
    search_queries: list[str] = field(
        default_factory=lambda: [
            "AI tools tricks hindi",
            "science facts space mystery hindi",
            "new technology future gadgets hindi",
            "amazing tech facts hindi",
            "isro nasa space discovery hindi",
        ]
    )
    target_channel_ids: list[str] = field(default_factory=list)
    shorts_per_run: int = 1
    clip_duration_sec: int = 22
    min_source_duration_sec: int = 180
    min_view_count: int = 20000
    max_video_age_days: int = 7
    font_name: str = "Poppins Black"
    privacy_status: str = "public"
    whisper_model: str = "small"
    region_code: str = "IN"
    prefer_hindi_hinglish: bool = True
    enable_memes: bool = False
    enable_sfx: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(BASE_DIR / ".env")
        raw_sa = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
        sa_info: dict[str, Any] = {}
        if raw_sa:
            if raw_sa.startswith("{"):
                sa_info = json.loads(raw_sa)
            elif Path(raw_sa).exists():
                sa_info = json.loads(Path(raw_sa).read_text(encoding="utf-8"))
            else:
                raise ValueError(
                    "GOOGLE_SERVICE_ACCOUNT_JSON must be valid JSON string or an existing file path."
                )

        def _clean_env(name: str) -> str:
            raw = os.getenv(name, "").strip().strip("'\"")
            return "".join(raw.split())

        return cls(
            google_sheet_id=_clean_env("GOOGLE_SHEET_ID"),
            service_account_info=sa_info,
            gemini_api_key=_clean_env("GEMINI_API_KEY"),
            youtube_client_id=_clean_env("YOUTUBE_CLIENT_ID"),
            youtube_client_secret=_clean_env("YOUTUBE_CLIENT_SECRET"),
            youtube_refresh_token=_clean_env("YOUTUBE_REFRESH_TOKEN"),
            giphy_api_key=_clean_env("GIPHY_API_KEY"),
            youtube_cookies_txt=os.getenv("YOUTUBE_COOKIES_TXT", "").strip(),
        )

    def apply_sheet_config(self, config: dict[str, str]) -> None:
        """Override runtime settings from key-value pairs stored in the Google Sheet Config tab."""
        if niche := config.get("niche_focus", "").strip():
            self.niche_focus = niche
        if queries := config.get("search_queries", "").strip():
            self.search_queries = [q.strip() for q in queries.split(",") if q.strip()]
        if channels := config.get("target_channel_ids", "").strip():
            self.target_channel_ids = [c.strip() for c in channels.split(",") if c.strip()]
        if val := config.get("shorts_per_run", "").strip():
            self.shorts_per_run = max(1, int(val))
        if val := config.get("clip_duration_sec", "").strip():
            self.clip_duration_sec = max(15, min(58, int(val)))
        if val := config.get("min_source_duration_sec", "").strip():
            self.min_source_duration_sec = max(60, int(val))
        if val := config.get("min_view_count", "").strip():
            self.min_view_count = max(0, int(val))
        if val := config.get("max_video_age_days", "").strip():
            self.max_video_age_days = max(1, int(val))
        if val := config.get("font_name", "").strip():
            self.font_name = val
        if val := config.get("privacy_status", "").strip().lower():
            if val in {"private", "unlisted", "public"}:
                self.privacy_status = val
        if val := config.get("whisper_model", "").strip():
            self.whisper_model = val
        if val := config.get("region_code", "").strip():
            self.region_code = val.upper()
        if val := config.get("prefer_hindi_hinglish", "").strip().lower():
            self.prefer_hindi_hinglish = val in {"1", "true", "yes", "on"}
        if val := config.get("enable_memes", "").strip().lower():
            self.enable_memes = val in {"1", "true", "yes", "on"}
        if val := config.get("enable_sfx", "").strip().lower():
            self.enable_sfx = val in {"1", "true", "yes", "on"}

    def ensure_dirs(self) -> None:
        for d in (ASSETS_DIR, FONTS_DIR, SFX_DIR, MEMES_DIR, WORK_DIR):
            d.mkdir(parents=True, exist_ok=True)
        local_ffmpeg_dir = BASE_DIR / "tools" / "ffmpeg"
        if local_ffmpeg_dir.exists():
            os.environ["PATH"] = f"{local_ffmpeg_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def build_ytdlp_base_args(cookies_file: Optional[Path] = None) -> list[str]:
    """Shared yt-dlp invocation with Deno/Node JS runtimes and EJS solver enabled."""
    args = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-warnings",
        "--js-runtimes",
        "deno",
        "--js-runtimes",
        "node",
        "--remote-components",
        "ejs:github",
    ]
    if cookies_file and cookies_file.exists():
        args.extend(["--cookies", str(cookies_file)])
    return args
