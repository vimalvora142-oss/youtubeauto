"""Main entrypoint for the automated cloud YouTube Shorts pipeline."""

from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path

from src.analyzer import fetch_video_info_and_transcript, plan_viral_clip
from src.assets import fetch_giphy_meme, prepare_all_assets
from src.config import MEMES_DIR, WORK_DIR, Settings
from src.discover import build_youtube_client, discover_candidate_videos
from src.editor import download_clip_segment, generate_thumbnail, render_final_short
from src.scheduler import check_schedule_slot, mark_slot_done, sync_video_performance
from src.sheets import IST, SheetManager
from src.uploader import upload_short


def run_pipeline() -> None:
    settings = Settings.from_env()
    settings.ensure_dirs()

    sheets = SheetManager(settings.google_sheet_id, settings.service_account_info)
    settings.apply_sheet_config(sheets.load_config())

    force_upload = os.getenv("FORCE_UPLOAD", "").strip().lower() in {"1", "true", "yes"}
    decision = check_schedule_slot(sheets)
    print(f"Scheduler: {decision.reason} | force={force_upload}", flush=True)
    if not force_upload and not decision.should_run:
        return

    cookies_file: Path | None = None
    if settings.youtube_cookies_txt:
        cookies_file = WORK_DIR / "cookies.txt"
        cookies_file.write_text(settings.youtube_cookies_txt, encoding="utf-8")

    font_path, sfx_map, meme_map = prepare_all_assets()
    youtube = build_youtube_client(settings)

    # Sync previous Shorts view stats so scheduler learns highest-view upload hours
    try:
        sync_video_performance(youtube, sheets)
    except Exception as exc:
        print(f"View performance sync skipped: {exc}", flush=True)

    used_ids = sheets.get_used_video_ids()
    candidates = discover_candidate_videos(youtube, settings, used_ids)
    print(f"Discovered {len(candidates)} candidate videos in niche '{settings.niche_focus}'.", flush=True)
    if not candidates:
        sheets.log("WARNING", f"No new candidate videos found in niche: {settings.niche_focus}")
        return

    uploaded_count = 0
    consecutive_failures = 0
    for candidate in candidates:
        if uploaded_count >= settings.shorts_per_run or consecutive_failures >= 5:
            break

        print(f"Processing: {candidate.video_id} | {candidate.title}", flush=True)
        job_dir = WORK_DIR / candidate.video_id
        if job_dir.exists():
            shutil.rmtree(job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)

        try:
            info, transcript = fetch_video_info_and_transcript(
                candidate.url, job_dir, cookies_file=cookies_file
            )
            print(f"Fetched info & {len(transcript)} transcript snippets.", flush=True)
            plan = plan_viral_clip(
                gemini_api_key=settings.gemini_api_key,
                video_title=candidate.title,
                channel_title=candidate.channel_title,
                niche_focus=settings.niche_focus,
                duration_sec=candidate.duration_sec,
                target_clip_sec=settings.clip_duration_sec,
                info=info,
                transcript_lines=transcript,
                available_memes=sorted(meme_map.keys()),
                available_sfx=sorted(sfx_map.keys()),
            )
            print(f"Planned clip {plan.start_sec}s-{plan.end_sec}s: {plan.short_title}", flush=True)

            if settings.enable_memes and settings.giphy_api_key:
                for cue in plan.cues:
                    if cue.kind == "meme" and cue.name not in meme_map:
                        gif = fetch_giphy_meme(cue.name, settings.giphy_api_key, MEMES_DIR)
                        if gif:
                            meme_map[cue.name] = gif

            raw_clip = job_dir / "raw_clip.mp4"
            download_clip_segment(
                video_url=candidate.url,
                start_sec=plan.start_sec,
                end_sec=plan.end_sec,
                output_mp4=raw_clip,
                cookies_file=cookies_file,
            )
            print("Downloaded clip segment.", flush=True)

            final_short = job_dir / "final_short.mp4"
            _, actual_dur = render_final_short(
                raw_clip_path=raw_clip,
                plan=plan,
                font_path=font_path,
                font_name=settings.font_name,
                whisper_model=settings.whisper_model,
                gemini_api_key=settings.gemini_api_key,
                sfx_map=sfx_map,
                meme_map=meme_map,
                work_dir=job_dir,
                output_short_path=final_short,
                enable_memes=settings.enable_memes,
                enable_sfx=settings.enable_sfx,
            )
            print(f"Rendered final Short ({actual_dur:.2f}s).", flush=True)

            thumb_path = job_dir / "thumbnail.jpg"
            generate_thumbnail(
                video_path=final_short,
                duration_sec=actual_dur,
                hook_text=plan.thumbnail_hook,
                font_path=font_path,
                output_thumb_path=thumb_path,
            )

            _, short_url = upload_short(
                youtube=youtube,
                video_path=final_short,
                thumbnail_path=thumb_path,
                title=plan.short_title,
                description=plan.description,
                tags=plan.tags,
                privacy_status=settings.privacy_status,
            )
            print(f"Uploaded Short: {short_url}", flush=True)

            now_ist = datetime.now(IST)
            sheets.record_video(
                video_id=candidate.video_id,
                channel_title=candidate.channel_title,
                source_title=candidate.title,
                source_url=candidate.url,
                clip_start_sec=plan.start_sec,
                clip_end_sec=plan.end_sec,
                short_title=plan.short_title,
                status="UPLOADED",
                short_url=short_url,
                upload_hour_ist=now_ist.hour,
            )
            if decision.slot_number in {1, 2}:
                mark_slot_done(sheets, decision.slot_number, now_ist)

            sheets.log(
                "INFO",
                f"Uploaded Short {short_url} (slot={decision.slot_number or 'manual'}, hour_ist={now_ist.hour}) from {candidate.video_id}",
            )
            uploaded_count += 1
            consecutive_failures = 0
        except Exception as exc:
            print(f"Failed {candidate.video_id}: {exc}", flush=True)
            consecutive_failures += 1
            sheets.record_video(
                video_id=candidate.video_id,
                channel_title=candidate.channel_title,
                source_title=candidate.title,
                source_url=candidate.url,
                clip_start_sec=0.0,
                clip_end_sec=0.0,
                short_title="",
                status=f"FAILED: {type(exc).__name__}",
                short_url="",
            )
            sheets.log("ERROR", f"Video {candidate.video_id} failed: {exc}")
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    if uploaded_count == 0:
        raise RuntimeError("Pipeline finished with 0 Shorts uploaded. Check Logs tab for details.")


if __name__ == "__main__":
    run_pipeline()
