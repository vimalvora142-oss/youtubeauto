"""Automated asset manager: downloads open-source fonts, generates SFX, and fetches/builds memes."""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from src.config import FONTS_DIR, MEMES_DIR, SFX_DIR

GOOGLE_FONT_URLS = {
    "Montserrat-ExtraBold.ttf": "https://github.com/google/fonts/raw/main/ofl/montserrat/Montserrat%5Bwght%5D.ttf",
    "Bangers-Regular.ttf": "https://github.com/google/fonts/raw/main/ofl/bangers/Bangers-Regular.ttf",
    "Poppins-Black.ttf": "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-Black.ttf",
}

DEFAULT_MEME_STICKERS = {
    "shocked": ("BRO WHAT?!", (255, 59, 48)),
    "laugh": ("AHAHAHA!!", (255, 204, 0)),
    "fire": ("NO WAY!!", (255, 149, 0)),
    "wait": ("WAIT FOR IT...", (52, 199, 89)),
    "brain": ("BIG BRAIN", (88, 86, 214)),
}


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 44100) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def ensure_fonts() -> Path:
    """Download open-source Google Fonts if missing and return primary font path."""
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in GOOGLE_FONT_URLS.items():
        dest = FONTS_DIR / filename
        if not dest.exists():
            try:
                resp = requests.get(url, timeout=20)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
            except Exception:
                continue

    for candidate in ("Bangers-Regular.ttf", "Poppins-Black.ttf", "Montserrat-ExtraBold.ttf"):
        p = FONTS_DIR / candidate
        if p.exists():
            return p
    return FONTS_DIR / "Montserrat-ExtraBold.ttf"


def ensure_starter_sfx() -> dict[str, Path]:
    """Generate clean royalty-free starter SFX WAVs if not already present."""
    SFX_DIR.mkdir(parents=True, exist_ok=True)
    sr = 44100

    # 1. Pop sound (punchy subtitle/meme pop)
    pop_path = SFX_DIR / "pop.wav"
    if not pop_path.exists():
        t = np.linspace(0, 0.14, int(sr * 0.14), endpoint=False)
        freq = np.linspace(750, 220, t.size)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        env = np.exp(-t * 28)
        _write_wav(pop_path, 0.8 * np.sin(phase) * env, sr)

    # 2. Vine-boom style bass hit
    boom_path = SFX_DIR / "boom.wav"
    if not boom_path.exists():
        t = np.linspace(0, 0.75, int(sr * 0.75), endpoint=False)
        freq = np.linspace(140, 42, t.size)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        env = np.exp(-t * 4.5)
        wave_sig = np.tanh(1.8 * np.sin(phase)) * env
        _write_wav(boom_path, 0.85 * wave_sig, sr)

    # 3. Whoosh transition
    whoosh_path = SFX_DIR / "whoosh.wav"
    if not whoosh_path.exists():
        t = np.linspace(0, 0.35, int(sr * 0.35), endpoint=False)
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 1, t.size)
        # Simple moving-average smoothing swept over time
        env = np.sin(np.pi * (t / 0.35)) ** 1.5
        kernel = np.ones(24) / 24
        filtered = np.convolve(noise, kernel, mode="same")
        _write_wav(whoosh_path, 0.7 * filtered * env, sr)

    # 4. Funny boing / spring
    boing_path = SFX_DIR / "boing.wav"
    if not boing_path.exists():
        t = np.linspace(0, 0.45, int(sr * 0.45), endpoint=False)
        freq = 320 + 180 * np.sin(2 * np.pi * 14 * t)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        env = np.exp(-t * 5.0)
        _write_wav(boing_path, 0.75 * np.sin(phase) * env, sr)

    # 5. Subscribe bell ding
    ding_path = SFX_DIR / "ding.wav"
    if not ding_path.exists():
        t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False)
        sig = (
            0.6 * np.sin(2 * np.pi * 1318.5 * t)
            + 0.3 * np.sin(2 * np.pi * 2637.0 * t)
            + 0.1 * np.sin(2 * np.pi * 3951.0 * t)
        )
        env = np.exp(-t * 5.5)
        _write_wav(ding_path, 0.75 * sig * env, sr)

    sfx_map: dict[str, Path] = {}
    for file in SFX_DIR.iterdir():
        if file.suffix.lower() in {".wav", ".mp3", ".ogg", ".m4a"}:
            sfx_map[file.stem.lower()] = file
    return sfx_map


def _load_pil_font(font_path: Optional[Path], size: int) -> ImageFont.ImageFont:
    if font_path and font_path.exists():
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def ensure_meme_stickers(font_path: Optional[Path] = None) -> dict[str, Path]:
    """Create crisp transparent PNG reaction meme stickers as guaranteed offline/cloud assets."""
    MEMES_DIR.mkdir(parents=True, exist_ok=True)
    font = _load_pil_font(font_path, 54)

    for key, (label, color) in DEFAULT_MEME_STICKERS.items():
        out_path = MEMES_DIR / f"{key}.png"
        if out_path.exists():
            continue
        img = Image.new("RGBA", (620, 170), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        # Rounded badge background
        draw.rounded_rectangle(
            [(10, 15), (610, 155)],
            radius=32,
            fill=(15, 15, 20, 220),
            outline=color + (255,),
            width=6,
        )
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = (620 - tw) // 2
        ty = (170 - th) // 2 - 4
        draw.text((tx + 3, ty + 3), label, font=font, fill=(0, 0, 0, 255))
        draw.text((tx, ty), label, font=font, fill=color + (255,))
        img.save(out_path, "PNG")

    memes: dict[str, Path] = {}
    for file in MEMES_DIR.iterdir():
        if file.suffix.lower() in {".png", ".gif", ".webp", ".mp4", ".mov"}:
            memes[file.stem.lower()] = file
    return memes


def fetch_giphy_meme(keyword: str, api_key: str, dest_dir: Path) -> Optional[Path]:
    """Optionally download a reaction GIF from GIPHY API if key is configured."""
    if not api_key or not keyword:
        return None
    safe_name = "".join(c if c.isalnum() else "_" for c in keyword.lower())[:40]
    cached = dest_dir / f"giphy_{safe_name}.gif"
    if cached.exists():
        return cached
    try:
        resp = requests.get(
            "https://api.giphy.com/v1/gifs/search",
            params={"api_key": api_key, "q": keyword, "limit": 3, "rating": "pg-13"},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])
        if not data:
            return None
        gif_url = data[0]["images"]["fixed_height"]["url"]
        gif_resp = requests.get(gif_url, timeout=20)
        gif_resp.raise_for_status()
        cached.write_bytes(gif_resp.content)
        return cached
    except Exception:
        return None


def prepare_all_assets() -> tuple[Path, dict[str, Path], dict[str, Path]]:
    """Ensure fonts, starter SFX, and meme overlays are ready."""
    font_path = ensure_fonts()
    sfx_map = ensure_starter_sfx()
    meme_map = ensure_meme_stickers(font_path)
    return font_path, sfx_map, meme_map
