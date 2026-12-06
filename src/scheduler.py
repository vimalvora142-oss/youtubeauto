"""Adaptive 2-Shorts-per-day IST scheduler: tests random time slots & locks onto high-view hours."""

from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.config import Settings
from src.sheets import IST, SheetManager, TIME_PERF_HEADERS

MORNING_WINDOW_HOURS = [8, 9, 10, 11, 12, 13, 14]
EVENING_WINDOW_HOURS = [17, 18, 19, 20, 21, 22, 23]
SHORT_ID_RE = re.compile(r"/shorts/([a-zA-Z0-9_-]{6,})")


@dataclass
class ScheduleDecision:
    should_run: bool
    slot_number: int  # 1, 2, or 0
    target_hour_ist: int
    date_ist: str
    mode: str
    reason: str


def pick_slot_hour(
    window_hours: list[int],
    perf_by_hour: dict[int, tuple[int, float]],
    *,
    explore_rate: float = 0.25,
    rng: random.Random | None = None,
) -> tuple[int, str]:
    """Choose either a random untested/under-tested hour or the top-view winning hour."""
    rand = rng or random.Random()
    tested_videos = sum(perf_by_hour.get(h, (0, 0.0))[0] for h in window_hours)

    # Explore early (fewer than 4 measured videos in this window) or periodically to adapt
    if tested_videos < 4 or rand.random() < explore_rate:
        min_count = min(perf_by_hour.get(h, (0, 0.0))[0] for h in window_hours)
        least_tested = [h for h in window_hours if perf_by_hour.get(h, (0, 0.0))[0] == min_count]
        return rand.choice(least_tested), "EXPLORE"

    # Target the hour with highest average views
    best_avg = max(perf_by_hour.get(h, (0, 0.0))[1] for h in window_hours)
    winners = [h for h in window_hours if perf_by_hour.get(h, (0, 0.0))[1] == best_avg]
    return rand.choice(winners), "TARGET_BEST"


def _load_perf_map(sheets: SheetManager) -> dict[int, tuple[int, float]]:
    """Read hour_ist -> (videos_count, avg_views) from Time_Performance tab."""
    rows = sheets.perf_ws.get_all_values()
    perf: dict[int, tuple[int, float]] = {}
    for row in rows[1:]:
        if len(row) >= 5 and row[0].strip().isdigit():
            hr = int(row[0].strip())
            cnt = int(float(row[2] or 0))
            avg = float(row[4] or 0.0)
            perf[hr] = (cnt, avg)
    return perf


def _count_todays_uploads_ist(sheets: SheetManager, date_ist: str) -> int:
    rows = sheets.used_ws.get_all_values()
    count = 0
    for row in rows[1:]:
        if len(row) < 10 or row[7].strip() != "UPLOADED":
            continue
        ts_str = row[9].strip()
        try:
            dt_utc = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            if dt_utc.astimezone(IST).strftime("%Y-%m-%d") == date_ist:
                count += 1
        except Exception:
            continue
    return count


def get_or_create_daily_plan(
    sheets: SheetManager,
    now_ist: datetime | None = None,
) -> tuple[int, list[str]]:
    """Return (row_index_1based, row_values) for today's IST schedule plan."""
    ref = now_ist or datetime.now(IST)
    date_ist = ref.strftime("%Y-%m-%d")
    rows = sheets.schedule_ws.get_all_values()
    for idx, row in enumerate(rows[1:], start=2):
        if row and row[0].strip() == date_ist:
            padded = row + [""] * (7 - len(row))
            return idx, padded[:7]

    perf = _load_perf_map(sheets)
    h1, mode1 = pick_slot_hour(MORNING_WINDOW_HOURS, perf)
    h2, mode2 = pick_slot_hour(EVENING_WINDOW_HOURS, perf)
    mode = "TARGET_BEST" if ("TARGET_BEST" in (mode1, mode2)) else "EXPLORE"
    new_row = [
        date_ist,
        str(h1),
        "PENDING",
        str(h2),
        "PENDING",
        mode,
        ref.strftime("%Y-%m-%d %H:%M:%S"),
    ]
    sheets.schedule_ws.append_row(new_row, value_input_option="USER_ENTERED")
    return len(rows) + 1, new_row


def check_schedule_slot(
    sheets: SheetManager,
    now_ist: datetime | None = None,
) -> ScheduleDecision:
    """Decide if an upload should happen in the current IST hour (strictly max 2/day)."""
    ref = now_ist or datetime.now(IST)
    date_ist = ref.strftime("%Y-%m-%d")
    current_hour = ref.hour

    uploaded_today = _count_todays_uploads_ist(sheets, date_ist)
    if uploaded_today >= 2:
        return ScheduleDecision(
            should_run=False,
            slot_number=0,
            target_hour_ist=current_hour,
            date_ist=date_ist,
            mode="DONE",
            reason=f"Daily cap reached ({uploaded_today}/2 Shorts uploaded today {date_ist}).",
        )

    _, plan = get_or_create_daily_plan(sheets, ref)
    s1_hour = int(plan[1] or 9)
    s1_status = plan[2].strip().upper()
    s2_hour = int(plan[3] or 20)
    s2_status = plan[4].strip().upper()
    mode = plan[5].strip() or "EXPLORE"

    if s1_status == "PENDING" and current_hour >= s1_hour and uploaded_today == 0:
        return ScheduleDecision(
            should_run=True,
            slot_number=1,
            target_hour_ist=s1_hour,
            date_ist=date_ist,
            mode=mode,
            reason=f"Slot 1 due (target {s1_hour:02d}:xx IST, now {current_hour:02d}:xx IST, mode={mode}).",
        )

    if s2_status == "PENDING" and current_hour >= s2_hour:
        return ScheduleDecision(
            should_run=True,
            slot_number=2,
            target_hour_ist=s2_hour,
            date_ist=date_ist,
            mode=mode,
            reason=f"Slot 2 due (target {s2_hour:02d}:xx IST, now {current_hour:02d}:xx IST, mode={mode}).",
        )

    return ScheduleDecision(
        should_run=False,
        slot_number=0,
        target_hour_ist=current_hour,
        date_ist=date_ist,
        mode=mode,
        reason=(
            f"Waiting for next slot today ({date_ist}): "
            f"Slot1={s1_hour:02d}h({s1_status}), Slot2={s2_hour:02d}h({s2_status}), now={current_hour:02d}h IST."
        ),
    )


def mark_slot_done(sheets: SheetManager, slot_number: int, now_ist: datetime | None = None) -> None:
    ref = now_ist or datetime.now(IST)
    row_idx, _ = get_or_create_daily_plan(sheets, ref)
    if slot_number == 1:
        sheets.schedule_ws.update_cell(row_idx, 3, "DONE")
    elif slot_number == 2:
        sheets.schedule_ws.update_cell(row_idx, 5, "DONE")
    sheets.schedule_ws.update_cell(row_idx, 7, ref.strftime("%Y-%m-%d %H:%M:%S"))


def sync_video_performance(youtube: Any, sheets: SheetManager) -> None:
    """Fetch live view counts for uploaded Shorts and update Time_Performance ranking."""
    rows = sheets.used_ws.get_all_values()
    now_utc = datetime.now(timezone.utc)

    short_rows: list[tuple[int, str, int, float]] = []
    for row_idx, row in enumerate(rows[1:], start=2):
        if len(row) < 10 or row[7].strip() != "UPLOADED":
            continue
        m = SHORT_ID_RE.search(row[8].strip())
        if not m:
            continue
        short_id = m.group(1)
        try:
            dt_utc = datetime.strptime(row[9].strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            age_h = (now_utc - dt_utc).total_seconds() / 3600.0
            hr_ist = int(row[10]) if len(row) > 10 and row[10].strip().isdigit() else dt_utc.astimezone(IST).hour
        except Exception:
            continue
        short_rows.append((row_idx, short_id, hr_ist, age_h))

    if not short_rows:
        return

    views_map: dict[str, int] = {}
    recent_ids = [r[1] for r in short_rows[-50:]]
    for idx in range(0, len(recent_ids), 50):
        batch = recent_ids[idx : idx + 50]
        resp = youtube.videos().list(part="statistics", id=",".join(batch)).execute()
        for item in resp.get("items", []):
            views_map[item["id"]] = int(item.get("statistics", {}).get("viewCount", 0))

    hour_stats: dict[int, list[int]] = {}
    for row_idx, short_id, hr_ist, age_h in short_rows:
        if short_id in views_map:
            views = views_map[short_id]
            sheets.used_ws.update_cell(row_idx, 12, views)
            # Only score slots once the Short has had at least 6 hours in the Shorts feed
            if age_h >= 6.0:
                hour_stats.setdefault(hr_ist, []).append(views)

    table_rows = [TIME_PERF_HEADERS]
    for window_name, hours in (("MORNING", MORNING_WINDOW_HOURS), ("EVENING", EVENING_WINDOW_HOURS)):
        best_avg = max((sum(hour_stats[h]) / len(hour_stats[h]) for h in hours if hour_stats.get(h)), default=0.0)
        for h in hours:
            vals = hour_stats.get(h, [])
            cnt = len(vals)
            tot = sum(vals)
            avg = round(tot / cnt, 1) if cnt else 0.0
            status = "BEST_TARGET" if (cnt > 0 and avg == best_avg and best_avg > 0) else ("TESTED" if cnt else "UNTESTED")
            table_rows.append([str(h), window_name, str(cnt), str(tot), str(avg), status])

    sheets.perf_ws.clear()
    sheets.perf_ws.update(values=table_rows, range_name="A1")


def _cli_check() -> None:
    settings = Settings.from_env()
    sheets = SheetManager(settings.google_sheet_id, settings.service_account_info)
    force = os.getenv("FORCE_UPLOAD", "").strip().lower() in {"1", "true", "yes"}
    decision = check_schedule_slot(sheets)
    should_run = True if force else decision.should_run
    print(f"Schedule check: should_run={should_run} | force={force} | {decision.reason}", flush=True)

    gh_out = os.getenv("GITHUB_OUTPUT", "").strip()
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"should_run={'true' if should_run else 'false'}\n")
            fh.write(f"slot_number={decision.slot_number}\n")


if __name__ == "__main__":
    _cli_check()
