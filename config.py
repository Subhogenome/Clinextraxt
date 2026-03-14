"""
config.py
---------
Single source of truth for all environment variables and constants.
Every other module imports from here — no bare os.environ calls elsewhere.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Groq ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY     = os.environ.get("GROQ_API_KEY", "")
GROQ_CHAT_MODEL  = os.environ.get("GROQ_CHAT_MODEL",  "llama-3.3-70b-versatile")
GROQ_AUDIO_MODEL = os.environ.get("GROQ_AUDIO_MODEL", "whisper-large-v3-turbo")

# ── Azure Document Intelligence (optional — high-quality OCR) ─────────────────
AZURE_DI_ENDPOINT = os.environ.get("AZURE_DI_ENDPOINT", "")
AZURE_DI_KEY      = os.environ.get("AZURE_DI_KEY", "")

# ── Pipeline ──────────────────────────────────────────────────────────────────
LLM_RETRIES      = 4
MAX_TEXT_CHARS   = 14_000   # characters sent to the LLM extraction prompt

# ── File type sets ────────────────────────────────────────────────────────────
AUDIO_EXTENSIONS = {"mp3", "wav", "m4a", "ogg", "flac"}
IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "tiff", "bmp"}

SUPPORTED_UPLOAD_TYPES = [
    "pdf", "jpg", "jpeg", "png", "tiff", "bmp",
    "docx", "xlsx", "csv", "txt", "json",
    "mp3", "wav", "m4a", "ogg", "flac",
]
