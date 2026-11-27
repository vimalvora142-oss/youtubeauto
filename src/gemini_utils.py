"""Shared Gemini JSON generation helper with automatic model fallback on transient spikes."""

from __future__ import annotations

from google import genai
from google.genai import types
from google.genai.errors import APIError

GEMINI_FALLBACK_MODELS = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
)


def generate_json_with_fallback(api_key: str, prompt: str) -> str:
    """Call Gemini (preferring gemini-4-hydrogen High) with JSON output and fast failover."""
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=60000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    last_error: Exception | None = None

    for model_name in GEMINI_FALLBACK_MODELS:
        try:
            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.HIGH
                ),
            )
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            return resp.text.strip()
        except APIError as exc:
            last_error = exc
            if getattr(exc, "code", None) in {400, 404, 429, 500, 503, 504}:
                continue
            raise

    if last_error is not None:
        raise last_error
    raise RuntimeError("No Gemini fallback models configured.")
