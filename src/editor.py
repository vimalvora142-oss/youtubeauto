"""High-quality FFmpeg video/audio editor, smart reframer, subtitle burner, and thumbnail generator."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from src.analyzer import ClipPlan
from src.config import FONTS_DIR, build_ytdlp_base_args
from src.framing import reframe_video_smart
from src.subtitles import extract_word_timings, generate_ass_subtitles, romanize_words_exact


def _escape_ffmpeg_path(path: Path) -> str:
    """Escape path for FFmpeg filter arguments (Windows and POSIX safe)."""
    return str(path.resolve()).replace("\\", "/").replace(":", r"\:")


def download_clip_segment(
    *,
    video_url: str,
    start_sec: float,
    end_sec: float,
    output_mp4: Path,
    cookies_file: Optional[Path] = None,
) -> Path:
    """Download highest-available source quality (up to 4K 2160p) for razor-sharp 9:16 framing."""
    cmd = build_ytdlp_base_args(cookies_file) + [
        "-f",
        "bv*[height<=2160]+ba/bv*[height<=1080]+ba/bv*+ba/b",
        "--merge-output-format",
        "mp4",
        "--download-sections",
        f"*{start_sec}-{end_sec}",
        "--force-keyframes-at-cuts",
        "-o",
        str(output_mp4),
        video_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "").strip()[-350:]
        raise RuntimeError(f"yt-dlp download failed ({res.returncode}): {err_tail}")

    if not output_mp4.exists():
        alt = sorted(output_mp4.parent.glob(f"{output_mp4.stem}.*"))
        if alt:
            alt[0].rename(output_mp4)
        else:
            raise RuntimeError("yt-dlp exited 0 but did not write clip file.")

    streams = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(output_mp4),
        ],
        text=True,
    ).splitlines()
    if "video" not in streams or "audio" not in streams:
        raise RuntimeError(f"Downloaded clip missing required A/V streams: {streams}")

    return output_mp4


def get_media_duration(media_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return float(out)


def extract_audio_wav(video_path: Path, wav_path: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ],
        check=True,
    )
    return wav_path


def render_final_short(
    *,
    raw_clip_path: Path,
    plan: ClipPlan,
    font_path: Path,
    font_name: str,
    whisper_model: str,
    gemini_api_key: str,
    sfx_map: dict[str, Path],
    meme_map: dict[str, Path],
    work_dir: Path,
    output_short_path: Path,
    enable_memes: bool = False,
    enable_sfx: bool = False,
) -> tuple[Path, float]:
    """Render high-quality 1080x1920 Short with smart zero-cutoff framing & pro subtitles."""
    # Step 1: Normalize timestamps cleanly before Whisper + smart framing (preserve native resolution & FPS)
    synced_clip = work_dir / "synced_clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-err_detect",
            "ignore_err",
            "-i",
            str(raw_clip_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-af",
            "aresample=async=1:first_pts=0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            "48000",
            str(synced_clip),
        ],
        check=True,
    )

    # Step 2: Smart shot-aware 9:16 reframing (subject tracking + cinema wide-fit fallback)
    punch_times = (
        [c.offset_sec for c in plan.cues if c.kind in {"sfx", "meme"}]
        if (enable_memes or enable_sfx)
        else []
    )
    reframed_clip = work_dir / "reframed_clip.mp4"
    _, actual_dur, out_fps = reframe_video_smart(
        input_path=synced_clip,
        output_path=reframed_clip,
        punch_times=punch_times,
        target_w=1080,
        target_h=1920,
    )

    # Step 3: Exact millisecond Whisper word timings + Hinglish cleanup + pro ASS subtitles
    wav_path = work_dir / "clip_audio.wav"
    extract_audio_wav(reframed_clip, wav_path)

    _, raw_words = extract_word_timings(wav_path, model_size=whisper_model)
    hinglish_words = romanize_words_exact(raw_words, gemini_api_key)

    ass_path = work_dir / "subtitles.ass"
    generate_ass_subtitles(
        words=hinglish_words,
        clip_duration_sec=actual_dur,
        font_name=font_name,
        output_ass_path=ass_path,
        top_hook=plan.top_hook,
    )

    # Step 4: Burn ASS subtitles (plus optional memes/SFX only if enabled) & master audio
    ffmpeg_inputs = ["-i", str(reframed_clip)]
    filter_parts: list[str] = []
    last_v = "0:v"
    input_idx = 1

    if enable_memes:
        meme_cues = [c for c in plan.cues if c.kind == "meme" and c.name in meme_map]
        for idx, cue in enumerate(meme_cues[:4]):
            meme_file = meme_map[cue.name]
            t0 = max(0.3, cue.offset_sec)
            t1 = min(actual_dur - 0.6, t0 + 1.5)
            if t1 <= t0 + 0.2:
                continue
            m_label = f"m{idx}"
            out_label = f"vm{idx}"

            if meme_file.suffix.lower() == ".gif":
                ffmpeg_inputs.extend(["-ignore_loop", "0", "-i", str(meme_file)])
                filter_parts.append(
                    f"[{input_idx}:v]scale=420:-1:flags=lanczos,setpts=PTS-STARTPTS+{t0:.2f}/TB[{m_label}]"
                )
                filter_parts.append(
                    f"[{last_v}][{m_label}]overlay=(W-w)/2:260:eof_action=pass:"
                    f"enable='between(t,{t0:.2f},{t1:.2f})'[{out_label}]"
                )
            else:
                ffmpeg_inputs.extend(["-loop", "1", "-i", str(meme_file)])
                filter_parts.append(f"[{input_idx}:v]scale=440:-1:flags=lanczos[{m_label}]")
                filter_parts.append(
                    f"[{last_v}][{m_label}]overlay=(W-w)/2:260:shortest=1:"
                    f"enable='between(t,{t0:.2f},{t1:.2f})'[{out_label}]"
                )

            last_v = out_label
            input_idx += 1

    ass_escaped = _escape_ffmpeg_path(ass_path)
    fonts_escaped = _escape_ffmpeg_path(FONTS_DIR)
    filter_parts.append(
        f"[{last_v}]subtitles='{ass_escaped}':fontsdir='{fonts_escaped}'[vfinal]"
    )

    # Crisp voice clarity EQ/compression + Shorts-optimal -13 LUFS mastering (SFX only if enabled)
    voice_chain = "[0:a]highpass=f=85,acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120,volume=1.05"
    if enable_sfx:
        audio_labels = [f"{voice_chain}[a0]"]
        mix_inputs = ["[a0]"]
        sfx_cues = [(c.offset_sec, sfx_map[c.name]) for c in plan.cues if c.kind == "sfx" and c.name in sfx_map]
        if "ding" in sfx_map and actual_dur > 3.5:
            sfx_cues.append((max(0.5, actual_dur - 3.0), sfx_map["ding"]))

        for idx, (offset_s, sfx_file) in enumerate(sfx_cues[:6]):
            ffmpeg_inputs.extend(["-i", str(sfx_file)])
            delay_ms = int(max(0, offset_s) * 1000)
            a_lbl = f"sfx{idx}"
            audio_labels.append(f"[{input_idx}:a]adelay={delay_ms}|{delay_ms},volume=0.55[{a_lbl}]")
            mix_inputs.append(f"[{a_lbl}]")
            input_idx += 1

        if len(mix_inputs) > 1:
            filter_parts.extend(audio_labels)
            filter_parts.append(
                f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=2:normalize=0,"
                "loudnorm=I=-13:TP=-1.0:LRA=9[afinal]"
            )
        else:
            filter_parts.append(f"{voice_chain},loudnorm=I=-13:TP=-1.0:LRA=9[afinal]")
    else:
        filter_parts.append(f"{voice_chain},loudnorm=I=-13:TP=-1.0:LRA=9[afinal]")

    cmd = [
        "ffmpeg",
        "-y",
        *ffmpeg_inputs,
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[vfinal]",
        "-map",
        "[afinal]",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-level:v",
        "4.2",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ar",
        "48000",
        "-r",
        f"{out_fps:.2f}",
        "-t",
        f"{actual_dur:.2f}",
        "-movflags",
        "+faststart",
        str(output_short_path),
    ]
    subprocess.run(cmd, check=True)
    return output_short_path, actual_dur


def generate_thumbnail(
    *,
    video_path: Path,
    duration_sec: float,
    hook_text: str,
    font_path: Path,
    output_thumb_path: Path,
) -> Path:
    """Capture a crisp frame and overlay bold viral hook text for the Short thumbnail."""
    frame_path = output_thumb_path.with_suffix(".raw.jpg")
    capture_at = min(max(1.0, duration_sec * 0.35), max(0.5, duration_sec - 1.0))
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{capture_at:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-update",
            "1",
            "-q:v",
            "1",
            str(frame_path),
        ],
        check=True,
    )

    img = Image.open(frame_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(str(font_path), size=84)
    except Exception:
        font = ImageFont.load_default()

    text = hook_text.strip().upper() or "WAIT FOR IT!!"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = max(30, (img.width - tw) // 2)
    ty = 150

    pad = 24
    draw.rounded_rectangle(
        [(tx - pad, ty - pad), (tx + tw + pad, ty + th + pad)],
        radius=22,
        fill=(210, 20, 28),
        outline=(255, 255, 255),
        width=5,
    )
    draw.text((tx + 4, ty + 4), text, font=font, fill=(0, 0, 0))
    draw.text((tx, ty), text, font=font, fill=(255, 238, 64))
    img.save(output_thumb_path, "JPEG", quality=95)
    frame_path.unlink(missing_ok=True)
    return output_thumb_path
