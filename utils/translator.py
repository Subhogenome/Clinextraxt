"""
utils/translator.py
-------------------
Detect non-English (specifically Hindi / Devanagari) text and translate it
to English before extraction so the LLM works with a consistent language.

Uses the same Groq LLM — no external translation API needed.
"""

import re
import logging

from utils.llm import chat

log = logging.getLogger(__name__)

# Devanagari Unicode block: U+0900–U+097F
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_TRANSLATION_SYSTEM = (
    "You are a professional medical translator. "
    "Translate the following text to accurate English. "
    "Preserve all medical terminology, drug names, numbers, units, and Roman numerals exactly. "
    "Do NOT summarize — translate the full text faithfully. "
    "Output ONLY the translated text, nothing else."
)


def contains_hindi(text: str) -> bool:
    """Return True if the text contains Devanagari script characters."""
    return bool(_DEVANAGARI_RE.search(text))


def translate_if_needed(text: str) -> tuple[str, bool]:
    """
    Translate text to English if it contains Hindi/Devanagari.

    Returns:
        (translated_text, was_translated)
        If no translation was needed, returns (original_text, False).
    """
    if not contains_hindi(text):
        return text, False

    log.info("Devanagari script detected — translating to English.")
    translated = chat(
        text[:15_000],
        system=_TRANSLATION_SYSTEM,
        max_tokens=4096,
    )

    if translated.startswith("LLM_ERROR"):
        log.warning("Translation failed — proceeding with original text.")
        return text, False

    return translated, True
