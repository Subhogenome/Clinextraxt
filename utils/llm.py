"""
utils/llm.py
------------
Thin Groq wrapper used by every core module.
Provides:  chat()  chat_json()  extract_json()  transcribe()
"""

import os
import re
import json
import time
import logging

from groq import Groq
from config import GROQ_API_KEY, GROQ_CHAT_MODEL, GROQ_AUDIO_MODEL, LLM_RETRIES

log = logging.getLogger(__name__)

_client: Groq | None = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set.\n"
                "Add it to a .env file or export it as an environment variable."
            )
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


# ── Text completion ────────────────────────────────────────────────────────────

def chat(
    prompt: str,
    system: str = "You are a helpful expert assistant. Be precise and concise.",
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> str:
    """
    Single-turn chat with exponential-backoff retry.
    Returns raw text, or 'LLM_ERROR: …' on total failure.
    """
    client   = _get_client()
    last_err = None

    for attempt in range(LLM_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=GROQ_CHAT_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()

        except Exception as exc:
            last_err = exc
            wait     = min(2 ** attempt, 20)
            log.warning("Groq attempt %d/%d failed: %s — retry in %ss",
                        attempt + 1, LLM_RETRIES, exc, wait)
            time.sleep(wait)

    return f"LLM_ERROR: {last_err}"


def chat_json(
    prompt: str,
    system: str = "You are a precise JSON-only assistant. Return valid JSON and nothing else.",
    **kwargs,
) -> dict | list:
    """chat() then parse the response as JSON. Returns {} on failure."""
    raw = chat(prompt, system=system, **kwargs)
    return extract_json(raw)


# ── JSON parsing ───────────────────────────────────────────────────────────────

def extract_json(text: str) -> dict | list:
    """
    Robustly extract JSON from an LLM response that may contain
    markdown fences, preamble text, or trailing commentary.
    """
    if not text or text.startswith("LLM_ERROR"):
        return {}

    cleaned = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    for open_c, close_c in [("{", "}"), ("[", "]")]:
        s = cleaned.find(open_c)
        e = cleaned.rfind(close_c)
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(cleaned[s : e + 1])
            except Exception:
                pass

    log.warning("extract_json: could not parse: %s", text[:200])
    return {}


# ── Audio transcription ────────────────────────────────────────────────────────

def transcribe(file_path: str) -> str:
    """Transcribe an audio file using Groq Whisper. Returns transcript text."""
    client = _get_client()
    with open(file_path, "rb") as f:
        result = client.audio.transcriptions.create(
            file=(os.path.basename(file_path), f),
            model=GROQ_AUDIO_MODEL,
            temperature=0.0,
            response_format="verbose_json",
        )
    return result.text
