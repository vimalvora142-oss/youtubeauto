"""Google Sheets manager for config, zero-repeat video tracking, adaptive schedule, and logs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import gspread
from google.oauth2.service_account import Credentials

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

IST = timezone(timedelta(hours=5, minutes=30))

DEFAULT_CONFIG_ROWS = [
    ["key", "value", "description"],
    [
        "niche_focus",
        "Tech, AI & Science Facts",
        "Single locked channel niche used for video filtering and Shorts scripting",
    ],
    [
        "search_queries",
        "AI tools tricks hindi, science facts space mystery hindi, new technology future gadgets hindi, amazing tech facts hindi, isro nasa space discovery hindi",
        "Comma-separated search topics strictly inside your target niche",
    ],
    [
        "target_channel_ids",
        "",
        "Optional comma-separated YouTube Channel IDs (e.g. UCxxxx) to pull highest-viewed videos from",
    ],
    ["shorts_per_run", "1", "Shorts created per triggered slot (daily cap is 2 slots/day)"],
    ["clip_duration_sec", "22", "Target Shorts clip duration in seconds (18-25s ideal for viral loop/retention)"],
    ["min_source_duration_sec", "180", "Minimum source long-video length in seconds (180 = 3 mins)"],
    ["min_view_count", "20000", "Minimum views on source video"],
    ["max_video_age_days", "7", "Prefer latest videos uploaded within this many days (auto-falls back if none found)"],
    ["font_name", "Poppins Black", "Subtitle font family name"],
    ["privacy_status", "public", "YouTube upload privacy: private, unlisted, or public"],
    ["whisper_model", "small", "Faster-Whisper model size: tiny, base, small, medium"],
    ["region_code", "IN", "YouTube trending region code (e.g. IN, US)"],
    ["prefer_hindi_hinglish", "true", "Boost Hindi/Hinglish spoken videos for higher Indian Shorts retention"],
    ["enable_memes", "false", "Overlay reaction meme stickers/GIFs (true/false)"],
    ["enable_sfx", "false", "Mix extra sound effects & ding into audio (true/false)"],
]

USED_VIDEOS_HEADERS = [
    "video_id",
    "channel_title",
    "source_title",
    "source_url",
    "clip_start_sec",
    "clip_end_sec",
    "short_title",
    "status",
    "short_url",
    "processed_at_utc",
    "upload_hour_ist",
    "latest_views",
]

SCHEDULE_STATE_HEADERS = [
    "date_ist",
    "slot_1_hour_ist",
    "slot_1_status",
    "slot_2_hour_ist",
    "slot_2_status",
    "mode",
    "updated_at_ist",
]

TIME_PERF_HEADERS = [
    "hour_ist",
    "window",
    "videos_count",
    "total_views",
    "avg_views",
    "status",
]

LOGS_HEADERS = ["timestamp_utc", "level", "message"]


class SheetManager:
    """Initializes and manages Config, Used_Videos, Schedule_State, Time_Performance, and Logs."""

    def __init__(self, sheet_id: str, service_account_info: dict[str, Any]) -> None:
        if not sheet_id or not service_account_info:
            raise ValueError("Both GOOGLE_SHEET_ID and GOOGLE_SERVICE_ACCOUNT_JSON are required.")
        creds = Credentials.from_service_account_info(service_account_info, scopes=SCOPES)
        client = gspread.authorize(creds)
        self.spreadsheet = client.open_by_key(sheet_id)
        self._ensure_tabs()

    def _get_or_create_ws(self, title: str, rows: int = 1000, cols: int = 12) -> gspread.Worksheet:
        try:
            return self.spreadsheet.worksheet(title)
        except gspread.WorksheetNotFound:
            return self.spreadsheet.add_worksheet(title=title, rows=rows, cols=cols)

    @staticmethod
    def _is_ws_empty(ws: gspread.Worksheet) -> bool:
        rows = ws.get_all_values()
        return not any(any(cell.strip() for cell in row) for row in rows)

    def _ensure_tabs(self) -> None:
        self.config_ws = self._get_or_create_ws("Config", rows=100, cols=4)
        if self._is_ws_empty(self.config_ws):
            self.config_ws.update(values=DEFAULT_CONFIG_ROWS, range_name="A1")

        self.used_ws = self._get_or_create_ws("Used_Videos", rows=2000, cols=12)
        if self._is_ws_empty(self.used_ws):
            self.used_ws.update(values=[USED_VIDEOS_HEADERS], range_name="A1")
        else:
            header = self.used_ws.row_values(1)
            if len(header) < len(USED_VIDEOS_HEADERS):
                self.used_ws.update(values=[USED_VIDEOS_HEADERS], range_name="A1")

        self.schedule_ws = self._get_or_create_ws("Schedule_State", rows=500, cols=7)
        if self._is_ws_empty(self.schedule_ws):
            self.schedule_ws.update(values=[SCHEDULE_STATE_HEADERS], range_name="A1")

        self.perf_ws = self._get_or_create_ws("Time_Performance", rows=100, cols=6)
        if self._is_ws_empty(self.perf_ws):
            self.perf_ws.update(values=[TIME_PERF_HEADERS], range_name="A1")

        self.logs_ws = self._get_or_create_ws("Logs", rows=2000, cols=3)
        if self._is_ws_empty(self.logs_ws):
            self.logs_ws.update(values=[LOGS_HEADERS], range_name="A1")

        for default_name in ("Sheet1", "sheet1"):
            try:
                ws = self.spreadsheet.worksheet(default_name)
                if self._is_ws_empty(ws) and len(self.spreadsheet.worksheets()) > 1:
                    self.spreadsheet.del_worksheet(ws)
            except gspread.WorksheetNotFound:
                pass

    def load_config(self) -> dict[str, str]:
        rows = self.config_ws.get_all_values()
        config: dict[str, str] = {}
        for row in rows[1:]:
            if len(row) >= 2 and row[0].strip():
                config[row[0].strip()] = row[1].strip()
        return config

    def get_used_video_ids(self) -> set[str]:
        col_values = self.used_ws.col_values(1)
        return {vid.strip() for vid in col_values[1:] if vid.strip()}

    def record_video(
        self,
        *,
        video_id: str,
        channel_title: str,
        source_title: str,
        source_url: str,
        clip_start_sec: float,
        clip_end_sec: float,
        short_title: str,
        status: str,
        short_url: str = "",
        upload_hour_ist: int | None = None,
    ) -> None:
        now_utc = datetime.now(timezone.utc)
        now_str = now_utc.strftime("%Y-%m-%d %H:%M:%S")
        hour_val = upload_hour_ist if upload_hour_ist is not None else now_utc.astimezone(IST).hour
        self.used_ws.append_row(
            [
                video_id,
                channel_title[:120],
                source_title[:180],
                source_url,
                round(clip_start_sec, 2),
                round(clip_end_sec, 2),
                short_title[:120],
                status,
                short_url,
                now_str,
                hour_val if status == "UPLOADED" else "",
                0 if status == "UPLOADED" else "",
            ],
            value_input_option="USER_ENTERED",
        )

    def clear_used_videos_keep_header(self) -> None:
        """Reset Used_Videos after wiping old off-niche Shorts on the channel."""
        self.used_ws.clear()
        self.used_ws.update(values=[USED_VIDEOS_HEADERS], range_name="A1")

    def log(self, level: str, message: str) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        self.logs_ws.append_row([now, level.upper(), message[:500]], value_input_option="USER_ENTERED")
