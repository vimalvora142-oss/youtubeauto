"""Unit tests for core helpers (no external API or FFmpeg required)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import Settings
from src.discover import parse_iso8601_duration
from src.subtitles import WordTiming, format_ass_time, generate_ass_subtitles


class CorePipelineTests(unittest.TestCase):
    def test_parse_iso8601_duration(self) -> None:
        self.assertEqual(parse_iso8601_duration("PT1H2M30S"), 3750)
        self.assertEqual(parse_iso8601_duration("PT15M"), 900)
        self.assertEqual(parse_iso8601_duration("PT45S"), 45)
        self.assertEqual(parse_iso8601_duration(""), 0)

    def test_format_ass_time(self) -> None:
        self.assertEqual(format_ass_time(0.0), "0:00:00.00")
        self.assertEqual(format_ass_time(12.345), "0:00:12.35")
        self.assertEqual(format_ass_time(65.999), "0:01:06.00")

    def test_apply_sheet_config(self) -> None:
        s = Settings(
            google_sheet_id="sheet123",
            service_account_info={},
            gemini_api_key="gem",
            youtube_client_id="cid",
            youtube_client_secret="csec",
            youtube_refresh_token="rtok",
        )
        s.apply_sheet_config(
            {
                "search_queries": "podcast hindi, gaming clips",
                "shorts_per_run": "2",
                "clip_duration_sec": "30",
                "font_name": "Bangers",
                "privacy_status": "public",
            }
        )
        self.assertEqual(s.search_queries, ["podcast hindi", "gaming clips"])
        self.assertEqual(s.shorts_per_run, 2)
        self.assertEqual(s.clip_duration_sec, 30)
        self.assertEqual(s.font_name, "Bangers")
        self.assertEqual(s.privacy_status, "public")

    def test_generate_ass_subtitles(self) -> None:
        words = [
            WordTiming("Bhai", 0.10, 0.45),
            WordTiming("kya", 0.46, 0.72),
            WordTiming("scene", 0.73, 1.10),
            WordTiming("hai!", 1.12, 1.50),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_ass = Path(tmp) / "test.ass"
            generate_ass_subtitles(
                words=words,
                clip_duration_sec=30.0,
                font_name="Montserrat ExtraBold",
                output_ass_path=out_ass,
            )
            text = out_ass.read_text(encoding="utf-8")
            self.assertIn("Montserrat ExtraBold", text)
            self.assertIn("BHAI", text)
            self.assertIn("SUBSCRIBE", text)
            self.assertIn("0:00:26.80", text)


if __name__ == "__main__":
    unittest.main()
