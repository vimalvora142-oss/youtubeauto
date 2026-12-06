"""Main entrypoint for the automated cloud YouTube Shorts pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path

from src.analyzer import fetch_video_info_and_transcript, plan_viral_clip
from src.assets import fetch_giphy_meme, prepare_all_assets
from src.config import MEMES_DIR, WORK_DIR, Settings
from src.discover import build_youtube_client, discover_candidate_videos
from src.editor import download_clip_segment, generate_thumbnail, render_final_short
from src.sheets import SheetManager
from src.uploader import upload_short


def run_pipeline() -> None:
    settings = Settings.from_env()
    settings.ensure_dirs()

    sheets = SheetManager(settings.google_sheet_id, settings.service_account_info)
    settings.apply_sheet_config(sheets.load_config())

    cookies_file: Path | None = None
    if settings.youtube_cookies_txt:
        cookies_file = WORK_DIR / "cookies.txt"
        cookies_file.write_text(settings.youtube_cookies_txt, encoding="utf-8")

    font_path, sfx_map, meme_map = prepare_all_assets()
    youtube = build_youtube_client(settings)
    used_ids = sheets.get_used_video_ids()

    candidates = discover_candidate_videos(youtube, settings, used_ids)
    print(f"Discovered {len(candidates)} candidate videos.", flush=True)
    if not candidates:
        sheets.log("WARNING", "No new candidate videos found matching Config criteria.")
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

            # Optionally enrich with GIPHY meme if configured
            if settings.giphy_api_key:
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
            )
            sheets.log("INFO", f"Uploaded Short {short_url} from {candidate.video_id}")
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
