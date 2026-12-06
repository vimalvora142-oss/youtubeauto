"""Unit tests for core helpers (no external API or FFmpeg required)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.analyzer import extract_energetic_windows
from src.config import Settings
from src.discover import (
    compute_age_hours,
    compute_trending_score,
    is_hindi_hinglish_video,
    is_on_niche_video,
    parse_iso8601_duration,
)
from src.framing import choose_shot_framing_mode, compute_clamped_crop_x, expand_face_to_person_box
from src.scheduler import MORNING_WINDOW_HOURS, pick_slot_hour
from src.subtitles import WordTiming, format_ass_time, generate_ass_subtitles


class CorePipelineTests(unittest.TestCase):
    def test_parse_iso8601_duration(self) -> None:
        self.assertEqual(parse_iso8601_duration("PT1H2M30S"), 3750)
        self.assertEqual(parse_iso8601_duration("PT15M"), 900)
        self.assertEqual(parse_iso8601_duration("PT45S"), 45)
        self.assertEqual(parse_iso8601_duration(""), 0)

    def test_trending_velocity_favors_fresh_viral(self) -> None:
        now = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
        fresh_ts = (now - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        old_ts = (now - timedelta(days=180)).strftime("%Y-%m-%dT%H:%M:%SZ")
        fresh_age = compute_age_hours(fresh_ts, now)
        old_age = compute_age_hours(old_ts, now)
        self.assertAlmostEqual(fresh_age, 6.0, places=2)
        self.assertGreater(
            compute_trending_score(400_000, fresh_age, is_most_popular=True),
            compute_trending_score(2_000_000, old_age, is_most_popular=False),
        )

    def test_niche_filter_blocks_off_topic_videos(self) -> None:
        self.assertFalse(
            is_on_niche_video(
                title="GTA 5 LIVE 🔥 #grandtheftauto5",
                category_id="20",
            )
        )
        self.assertFalse(
            is_on_niche_video(
                title="Pati Brahmachari | Full Episode 484 | Dangal TV",
                category_id="24",
            )
        )
        self.assertFalse(
            is_on_niche_video(
                title="Marvel’s Iron Man | Official Reveal Trailer",
                category_id="24",
            )
        )
        self.assertTrue(
            is_on_niche_video(
                title="OpenAI New AI Model Explained in Hindi",
                category_id="28",
            )
        )
        self.assertTrue(
            is_on_niche_video(
                title="ISRO Space Mission & Quantum Computing Discovery",
                category_id="28",
            )
        )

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
                "max_video_age_days": "5",
                "font_name": "Poppins Black",
                "privacy_status": "public",
                "enable_memes": "false",
                "enable_sfx": "false",
            }
        )
        self.assertEqual(s.search_queries, ["podcast hindi", "gaming clips"])
        self.assertEqual(s.shorts_per_run, 2)
        self.assertEqual(s.clip_duration_sec, 30)
        self.assertEqual(s.max_video_age_days, 5)
        self.assertEqual(s.font_name, "Poppins Black")
        self.assertEqual(s.privacy_status, "public")
        self.assertFalse(s.enable_memes)
        self.assertFalse(s.enable_sfx)

    def test_smart_framing_decisions(self) -> None:
        # Single speaker fits cleanly inside 9:16 tracked crop (crop_w = 608 on 1920x1080)
        single = [expand_face_to_person_box(300, 200, 120, 120, 1920, 1080)]
        self.assertEqual(choose_shot_framing_mode([single] * 10, 1920, 1080), "track_crop")

        # Two speakers on opposite sides must switch to cinema_fit so neither gets cut
        two_people = [
            expand_face_to_person_box(220, 220, 120, 120, 1920, 1080),
            expand_face_to_person_box(1520, 220, 120, 120, 1920, 1080),
        ]
        self.assertEqual(choose_shot_framing_mode([two_people] * 10, 1920, 1080), "cinema_fit")

        # Clamped crop keeps subject completely inside [crop_x, crop_x + crop_w]
        crop_x = compute_clamped_crop_x(120, 40, 320, 608, 1920)
        self.assertGreaterEqual(40, crop_x)
        self.assertLessEqual(320, crop_x + 608)

    def test_adaptive_scheduler_explore_and_target_best(self) -> None:
        import random

        rng = random.Random(42)
        # Early phase (<4 measured videos): explores untested hours
        hr_explore, mode_explore = pick_slot_hour(
            MORNING_WINDOW_HOURS,
            {9: (1, 200.0)},
            explore_rate=0.0,
            rng=rng,
        )
        self.assertEqual(mode_explore, "EXPLORE")
        self.assertIn(hr_explore, MORNING_WINDOW_HOURS)
        self.assertNotEqual(hr_explore, 9)

        # Target phase (>=4 measured videos & explore_rate=0): picks highest avg-view hour
        perf = {8: (2, 400.0), 9: (2, 1200.0), 11: (2, 8500.0), 13: (2, 600.0)}
        hr_best, mode_best = pick_slot_hour(
            MORNING_WINDOW_HOURS,
            perf,
            explore_rate=0.0,
            rng=rng,
        )
        self.assertEqual(mode_best, "TARGET_BEST")
        self.assertEqual(hr_best, 11)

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
                font_name="Poppins Black",
                output_ass_path=out_ass,
                top_hook="PODCAST KA SACH",
            )
            text = out_ass.read_text(encoding="utf-8")
            self.assertIn("Poppins Black", text)
            self.assertIn("BHAI", text)
            self.assertIn("PODCAST KA SACH", text)
            self.assertIn("SUBSCRIBE", text)
            self.assertIn("0:00:27.00", text)

    def test_hindi_boost_and_energetic_windows(self) -> None:
        self.assertTrue(
            is_hindi_hinglish_video(
                title="AI Se Video Kaise Banaye? 2026 Trick",
                default_audio_language="hi",
            )
        )
        self.assertFalse(
            is_hindi_hinglish_video(
                title="Cryptography crisis and exotic spheres news",
                default_audio_language="en",
            )
        )
        self.assertGreater(
            compute_trending_score(50_000, 12.0, is_hindi_hinglish=True),
            compute_trending_score(50_000, 12.0, is_hindi_hinglish=False),
        )
        lines = [
            {"start": 0.0, "end": 5.0, "text": "hello"},
            {"start": 20.0, "end": 25.0, "text": "ye dekho isro ne aaj kya amazing discovery kari hai duniya hairan hai"},
            {"start": 25.0, "end": 35.0, "text": "space telescope se mili nayi tasveer sabko shock kar degi"},
        ]
        wins = extract_energetic_windows(lines, duration_sec=60, window_sec=22)
        self.assertTrue(wins)
        self.assertGreater(wins[0]["words_per_sec"], 0.8)


if __name__ == "__main__":
    unittest.main()
