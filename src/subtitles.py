"""Exact millisecond word-level Hinglish/English subtitles + pro ASS animator."""

from __future__ import annotations

import json
import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

from src.gemini_utils import generate_json_with_fallback

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")


@dataclass
class WordTiming:
    text: str
    start: float
    end: float


def format_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    cs = int(round((secs - int(secs)) * 100))
    whole_s = int(secs)
    if cs >= 100:
        cs = 0
        whole_s += 1
    return f"{hrs}:{mins:02d}:{whole_s:02d}.{cs:02d}"


def _load_wav_float32(wav_path: Path) -> np.ndarray:
    """Load 16kHz mono PCM WAV directly via stdlib wave, bypassing PyAV metadata_errors issues."""
    with wave.open(str(wav_path), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def extract_word_timings(audio_path: Path, model_size: str = "small") -> tuple[str, list[WordTiming]]:
    """Transcribe exact clipped audio using Faster-Whisper with word-level timestamps."""
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    audio_array = _load_wav_float32(audio_path)
    segments, info = model.transcribe(
        audio_array,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        initial_prompt="Hindi and English Hinglish podcast comedy gaming conversation.",
    )
    words: list[WordTiming] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            token = w.word.strip()
            if token:
                words.append(WordTiming(text=token, start=float(w.start), end=float(w.end)))
    return info.language, words


def _fallback_romanize(word: str) -> str:
    if DEVANAGARI_RE.search(word):
        roman = transliterate(word, sanscript.DEVANAGARI, sanscript.ITRANS)
        return re.sub(r"[^a-zA-Z0-9'?!.,-]", "", roman).lower()
    return re.sub(r"[^\x00-\x7F]", "", word)


def romanize_words_exact(words: list[WordTiming], gemini_api_key: str) -> list[WordTiming]:
    """Convert non-ASCII/Hindi words 1-to-1 into crisp Hinglish keeping exact timestamps."""
    if not words:
        return words

    needs_conversion = any(NON_ASCII_RE.search(w.text) for w in words)
    if not needs_conversion:
        return words

    raw_tokens = [w.text for w in words]
    prompt = (
        "Convert each token in this JSON list into natural spoken Hinglish written ONLY in "
        "clean ASCII English letters (example: 'भाई' -> 'bhai', 'क्या' -> 'kya', 'एकदम' -> 'ekdum'). "
        f"CRITICAL: Return a JSON array of the EXACT same length ({len(raw_tokens)} items), "
        "preserving punctuation and 1-to-1 word alignment.\n"
        f"Input: {json.dumps(raw_tokens, ensure_ascii=False)}"
    )
    try:
        raw = generate_json_with_fallback(gemini_api_key, prompt)
        converted = json.loads(raw)
        if isinstance(converted, list) and len(converted) == len(words):
            return [
                WordTiming(text=str(tok).strip() or _fallback_romanize(w.text), start=w.start, end=w.end)
                for w, tok in zip(words, converted)
            ]
    except Exception:
        pass

    return [WordTiming(text=_fallback_romanize(w.text), start=w.start, end=w.end) for w in words]


def _group_words_into_phrases(
    words: list[WordTiming],
    max_words: int = 3,
    max_chars: int = 18,
) -> list[list[WordTiming]]:
    phrases: list[list[WordTiming]] = []
    current: list[WordTiming] = []
    current_chars = 0

    for w in words:
        clean_len = len(w.text.strip())
        # Break phrase on natural pauses (>0.26s) or character budget so lines stay clean & punchy
        if current and (
            (w.start - current[-1].end) > 0.26
            or (current_chars + clean_len + 1) > max_chars
        ):
            phrases.append(current)
            current = []
            current_chars = 0

        current.append(w)
        current_chars += clean_len + (1 if current_chars > 0 else 0)
        ends_sentence = w.text.endswith((".", "!", "?", ","))
        if len(current) >= max_words or ends_sentence:
            phrases.append(current)
            current = []
            current_chars = 0

    if current:
        phrases.append(current)
    return phrases


def _clean_ass_text(text: str) -> str:
    """Strip ASS tag braces and unsupported emoji/non-ASCII glyphs so fonts never render tofu boxes."""
    no_braces = text.replace("{", "").replace("}", "")
    ascii_only = re.sub(r"[^\x20-\x7E]", "", no_braces)
    return re.sub(r"\s+", " ", ascii_only).strip()


def generate_ass_subtitles(
    *,
    words: list[WordTiming],
    clip_duration_sec: float,
    font_name: str,
    output_ass_path: Path,
    top_hook: str = "",
) -> Path:
    """Create pro creator-style word-locked ASS subtitles, top hook pill, and CTA badge."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},88,&H00FFFFFF,&H0000EAFF,&H00000000,&HB8000000,-1,0,0,0,100,100,1,0,1,7,4,2,64,64,420,1
Style: Hook,{font_name},52,&H0000EAFF,&H00FFFFFF,&H00000000,&HD8101018,-1,0,0,0,100,100,1,0,3,14,0,8,70,70,120,1
Style: CTA,{font_name},50,&H00FFFFFF,&H0000EAFF,&H00000000,&HD81414DC,-1,0,0,0,100,100,2,0,3,12,0,2,50,50,270,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    # Top retention hook pill for the first 3.8 seconds (clear of faces & bottom UI)
    clean_hook = _clean_ass_text(top_hook).upper()
    if clean_hook and clip_duration_sec > 4.5:
        hook_end = min(3.8, clip_duration_sec - 3.2)
        if hook_end > 0.8:
            hook_text = r"{\fad(160,240)\fscx95\fscy95\t(0,160,\fscx103\fscy103)}" + clean_hook
            lines.append(
                f"Dialogue: 2,{format_ass_time(0.10)},{format_ass_time(hook_end)},"
                f"Hook,,0,0,0,,{hook_text}\n"
            )

    # Exact word-locked highlight: crisp 2-3 word chunks with alternating punch accent colors
    phrases = _group_words_into_phrases(words, max_words=3, max_chars=18)
    for phrase_idx, phrase in enumerate(phrases):
        for active_idx, active_word in enumerate(phrase):
            start_t = active_word.start
            if active_idx + 1 < len(phrase):
                next_start = phrase[active_idx + 1].start
                end_t = max(start_t + 0.04, min(active_word.end + 0.05, next_start))
            else:
                end_t = max(start_t + 0.08, active_word.end)

            rendered_tokens: list[str] = []
            for idx, w in enumerate(phrase):
                clean = _clean_ass_text(w.text).upper()
                if not clean:
                    continue
                if idx == active_idx:
                    is_punch = len(clean) >= 6 or clean.endswith(("!", "?"))
                    accent_bgr = "&H0048FF55&" if (is_punch and phrase_idx % 2 == 1) else "&H0000EAFF&"
                    rendered_tokens.append(
                        rf"{{\c{accent_bgr}\fscx116\fscy116\t(0,65,\fscx102\fscy102)}}"
                        + clean
                        + r"{\r}"
                    )
                else:
                    rendered_tokens.append(clean)

            if not rendered_tokens:
                continue

            entry_fx = r"{\fscx96\fscy96\t(0,55,\fscx100\fscy100)}" if active_idx == 0 else ""
            dialogue = (
                f"Dialogue: 0,{format_ass_time(start_t)},{format_ass_time(end_t)},"
                f"Default,,0,0,0,,{entry_fx}{' '.join(rendered_tokens)}\n"
            )
            lines.append(dialogue)

    # Clean CTA pill in final 3.0 seconds
    cta_start = max(0.0, clip_duration_sec - 3.0)
    cta_end = clip_duration_sec
    cta_text = (
        r"{\fad(200,150)\fscx94\fscy94\t(0,180,\fscx102\fscy102)}"
        r"LIKE  •  SHARE  •  SUBSCRIBE"
    )
    lines.append(
        f"Dialogue: 2,{format_ass_time(cta_start)},{format_ass_time(cta_end)},"
        f"CTA,,0,0,0,,{cta_text}\n"
    )

    output_ass_path.write_text("".join(lines), encoding="utf-8")
    return output_ass_path
