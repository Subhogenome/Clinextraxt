"""
core/reader.py
--------------
Extract raw text (and optional table data) from any supported file type.

Priority for PDFs and images:
  1. Azure Document Intelligence  (optional, high-quality OCR)
  2. pdfplumber                   (PDF fallback)
  3. python-docx / pandas         (DOCX / XLSX / CSV)
  4. Groq Whisper                 (audio)

Public API:
    read(filename, raw_bytes) -> tuple[str, list[dict]]
        Returns (text_content, tables)
        tables is a list of {"name": str, "rows": list[list[str]]}
"""

import io
import os
import tempfile
import time
import logging

import pdfplumber
import requests

from config                  import (AZURE_DI_ENDPOINT, AZURE_DI_KEY,
                                     AUDIO_EXTENSIONS, IMAGE_EXTENSIONS)
from utils.llm               import transcribe
from utils.image_enhancer    import enhance

log = logging.getLogger(__name__)


# ── Azure Document Intelligence ───────────────────────────────────────────────

def _azure_di(raw_bytes: bytes) -> tuple[str, list]:
    """
    Submit raw bytes to Azure DI and return (markdown_text, tables).
    Raises on failure so callers can fall back to local extraction.
    """
    url = (
        f"{AZURE_DI_ENDPOINT}/documentintelligence/documentModels/"
        f"prebuilt-layout:analyze"
        f"?api-version=2024-02-29-preview&outputContentFormat=markdown"
    )
    r = requests.post(
        url,
        headers={
            "Ocp-Apim-Subscription-Key": AZURE_DI_KEY,
            "Content-Type":              "application/octet-stream",
        },
        data=raw_bytes,
        timeout=60,
    )
    r.raise_for_status()

    op_url = r.headers.get("Operation-Location") or r.headers.get("operation-location")
    if not op_url:
        raise RuntimeError("No Operation-Location header returned by Azure DI.")

    for _ in range(60):
        time.sleep(1)
        poll   = requests.get(
            op_url,
            headers={"Ocp-Apim-Subscription-Key": AZURE_DI_KEY},
            timeout=30,
        )
        data   = poll.json()
        status = data.get("status", "")

        if status == "succeeded":
            content = data["analyzeResult"]["content"]
            tables  = _parse_di_tables(data["analyzeResult"].get("tables", []))
            return content, tables

        if status == "failed":
            raise RuntimeError(f"Azure DI analysis failed: {data}")

    raise RuntimeError("Azure DI timed out after 60 s.")


def _parse_di_tables(raw_tables: list) -> list[dict]:
    """Convert Azure DI table objects to {"name": str, "rows": list[list[str]]} format."""
    result = []
    for i, tbl in enumerate(raw_tables):
        rows = tbl.get("rowCount", 0)
        cols = tbl.get("columnCount", 0)
        if not rows or not cols:
            continue
        matrix = [[""] * cols for _ in range(rows)]
        for cell in tbl.get("cells", []):
            r, c = cell.get("rowIndex", 0), cell.get("columnIndex", 0)
            matrix[r][c] = cell.get("content", "")
        result.append({"name": f"Table {i + 1}", "rows": matrix})
    return result


# ── Local extraction fallbacks ────────────────────────────────────────────────

def _read_pdf(raw_bytes: bytes) -> tuple[str, list]:
    try:
        tables = []
        pages  = []
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                pages.append(text)
                for tbl in (page.extract_tables() or []):
                    tables.append({"name": f"Page {i+1} Table", "rows": tbl})
        return "\n\n".join(pages), tables
    except Exception as exc:
        return f"PDF extraction failed: {exc}", []


def _read_docx(raw_bytes: bytes) -> tuple[str, list]:
    try:
        import docx as _docx
        doc  = _docx.Document(io.BytesIO(raw_bytes))
        text = "\n".join(p.text for p in doc.paragraphs)
        return text, []
    except Exception as exc:
        return f"DOCX extraction failed: {exc}", []


def _read_xlsx(raw_bytes: bytes) -> tuple[str, list]:
    try:
        import pandas as pd
        df     = pd.read_excel(io.BytesIO(raw_bytes))
        text   = df.to_string(index=False)
        tables = [{"name": "Sheet 1", "rows": [df.columns.tolist()] + df.values.tolist()}]
        return text, tables
    except Exception as exc:
        return f"XLSX extraction failed: {exc}", []


def _read_csv(raw_bytes: bytes) -> tuple[str, list]:
    try:
        import pandas as pd
        df     = pd.read_csv(io.BytesIO(raw_bytes))
        text   = df.to_string(index=False)
        tables = [{"name": "CSV", "rows": [df.columns.tolist()] + df.values.tolist()}]
        return text, tables
    except Exception as exc:
        return f"CSV extraction failed: {exc}", []


def _read_json(raw_bytes: bytes) -> tuple[str, list]:
    import json as _json
    try:
        parsed = _json.loads(raw_bytes.decode("utf-8"))
        return _json.dumps(parsed, indent=2), []
    except Exception as exc:
        return f"JSON parse failed: {exc}", []


def _read_audio(raw_bytes: bytes, ext: str) -> tuple[str, list]:
    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name
    try:
        text = transcribe(tmp_path)
        return text, []
    except Exception as exc:
        return f"Audio transcription failed: {exc}", []
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ── Public API ─────────────────────────────────────────────────────────────────

def read(filename: str, raw_bytes: bytes) -> tuple[str, list]:
    """
    Extract text and tables from any supported file.

    Args:
        filename:  original filename (used to determine file type)
        raw_bytes: raw file content

    Returns:
        (text, tables)
        - text:   plain string content
        - tables: list of {"name": str, "rows": list[list]} dicts (may be empty)
    """
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    # ── Audio ──────────────────────────────────────────────────────────────────
    if ext in AUDIO_EXTENSIONS:
        log.info("[%s] Audio — transcribing via Groq Whisper.", filename)
        return _read_audio(raw_bytes, ext)

    # ── Images — enhance then Azure DI ────────────────────────────────────────
    if ext in IMAGE_EXTENSIONS:
        log.info("[%s] Image — enhancing + sending to Azure DI.", filename)
        enhanced = enhance(raw_bytes)
        if AZURE_DI_ENDPOINT and AZURE_DI_KEY:
            try:
                return _azure_di(enhanced)
            except Exception as exc:
                log.warning("[%s] Azure DI failed for image: %s", filename, exc)
        return "Image OCR requires Azure Document Intelligence credentials.", []

    # ── PDF — try Azure DI, fall back to pdfplumber ───────────────────────────
    if ext == "pdf":
        if AZURE_DI_ENDPOINT and AZURE_DI_KEY:
            try:
                log.info("[%s] PDF — trying Azure DI.", filename)
                return _azure_di(raw_bytes)
            except Exception as exc:
                log.warning("[%s] Azure DI failed: %s — using pdfplumber.", filename, exc)
        return _read_pdf(raw_bytes)

    # ── Structured / text formats ─────────────────────────────────────────────
    if ext == "docx":
        return _read_docx(raw_bytes)

    if ext in ("xlsx", "xls"):
        return _read_xlsx(raw_bytes)

    if ext == "csv":
        return _read_csv(raw_bytes)

    if ext == "json":
        return _read_json(raw_bytes)

    # Plain text fallback (TXT, MD, etc.)
    return raw_bytes.decode("utf-8", errors="ignore"), []
