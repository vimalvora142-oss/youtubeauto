"""Exact millisecond word-level Hinglish/English subtitles + animated ASS generator."""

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
    return word


def romanize_words_exact(words: list[WordTiming], gemini_api_key: str) -> list[WordTiming]:
    """Convert Hindi/Devanagari words 1-to-1 into natural Hinglish keeping exact timestamps."""
    if not words:
        return words

    needs_conversion = any(DEVANAGARI_RE.search(w.text) for w in words)
    if not needs_conversion:
        return words

    raw_tokens = [w.text for w in words]
    prompt = (
        "Convert each token in this JSON list into natural spoken Hinglish written ONLY in "
        "English (Latin) letters (example: 'भाई' -> 'bhai', 'क्या' -> 'kya'). "
        f"CRITICAL: Return a JSON array of the EXACT same length ({len(raw_tokens)} items), "
        "preserving punctuation and 1-to-1 word alignment.\n"
        f"Input: {json.dumps(raw_tokens, ensure_ascii=False)}"
    )
    try:
        raw = generate_json_with_fallback(gemini_api_key, prompt)
        converted = json.loads(raw)
        if isinstance(converted, list) and len(converted) == len(words):
            return [
                WordTiming(text=str(tok).strip() or w.text, start=w.start, end=w.end)
                for w, tok in zip(words, converted)
            ]
    except Exception:
        pass

    return [WordTiming(text=_fallback_romanize(w.text), start=w.start, end=w.end) for w in words]


def _group_words_into_phrases(words: list[WordTiming], max_words: int = 2) -> list[list[WordTiming]]:
    phrases: list[list[WordTiming]] = []
    current: list[WordTiming] = []
    for w in words:
        # Break phrase if there is a natural pause (>0.35s) so captions never linger early/late
        if current and (w.start - current[-1].end) > 0.35:
            phrases.append(current)
            current = []
        current.append(w)
        ends_sentence = w.text.endswith((".", "!", "?"))
        if len(current) >= max_words or ends_sentence:
            phrases.append(current)
            current = []
    if current:
        phrases.append(current)
    return phrases


def generate_ass_subtitles(
    *,
    words: list[WordTiming],
    clip_duration_sec: float,
    font_name: str,
    output_ass_path: Path,
) -> Path:
    """Create millisecond-locked active-word ASS subtitles + Like/Share/Subscribe CTA."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},96,&H00FFFFFF,&H0000FFFF,&H00000000,&H90000000,-1,0,0,0,100,100,2,0,1,8,4,2,60,60,480,1
Style: CTA,{font_name},62,&H00FFFFFF,&H0000FFFF,&H00000000,&HD01515E5,-1,0,0,0,100,100,2,0,3,10,0,2,40,40,320,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    # Exact word-locked highlight: shows 1-2 words only during the active word's exact [start, end]
    phrases = _group_words_into_phrases(words, max_words=2)
    for phrase in phrases:
        for active_idx, active_word in enumerate(phrase):
            start_t = active_word.start
            if active_idx + 1 < len(phrase):
                next_start = phrase[active_idx + 1].start
                end_t = max(start_t + 0.04, min(active_word.end + 0.05, next_start))
            else:
                end_t = max(start_t + 0.08, active_word.end)

            rendered_tokens: list[str] = []
            for idx, w in enumerate(phrase):
                clean = w.text.replace("{", "").replace("}", "").upper()
                if idx == active_idx:
                    rendered_tokens.append(
                        r"{\c&H00FFFF&\fscx116\fscy116\t(0,60,\fscx104\fscy104)}"
                        + clean
                        + r"{\r}"
                    )
                else:
                    rendered_tokens.append(clean)

            dialogue = (
                f"Dialogue: 0,{format_ass_time(start_t)},{format_ass_time(end_t)},"
                f"Default,,0,0,0,,{' '.join(rendered_tokens)}\n"
            )
            lines.append(dialogue)

    # Like, Share & Subscribe CTA banner in last 3.2 seconds (above Shorts bottom UI)
    cta_start = max(0.0, clip_duration_sec - 3.2)
    cta_end = clip_duration_sec
    cta_text = (
        r"{\fad(220,150)\fscx92\fscy92\t(0,200,\fscx104\fscy104)}"
        r"LIKE  •  SHARE  •  SUBSCRIBE"
    )
    lines.append(
        f"Dialogue: 2,{format_ass_time(cta_start)},{format_ass_time(cta_end)},"
        f"CTA,,0,0,0,,{cta_text}\n"
    )

    output_ass_path.write_text("".join(lines), encoding="utf-8")
    return output_ass_path
