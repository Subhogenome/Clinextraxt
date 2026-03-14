"""
core/pipeline.py
----------------
Orchestrates the full per-document processing pipeline:
  1. Read raw bytes → plain text + tables      (core.reader)
  2. Translate if non-English                  (utils.translator)
  3. LLM structured extraction                 (core.extractor)
  4. Register fields with SchemaTracker        (core.schema_tracker)
  5. Align to unified schema                   (core.schema_tracker)

Also provides batch processing with progress reporting.

Public API:
    process_file(filename, raw_bytes, tracker) -> ProcessedDoc
    process_batch(files, progress_cb)          -> list[ProcessedDoc]

ProcessedDoc is a plain dataclass with all results for one file.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from core.reader         import read
from core.extractor      import extract
from core.schema_tracker import SchemaTracker
from utils.translator    import translate_if_needed

log = logging.getLogger(__name__)


@dataclass
class ProcessedDoc:
    """All results for a single processed document."""
    filename:     str
    raw_text:     str
    tables:       list[dict]
    extracted:    dict           # aligned to unified schema
    translated:   bool = False   # True if source was non-English
    error:        str  = ""      # non-empty if processing failed


def process_file(
    filename: str,
    raw_bytes: bytes,
    tracker: SchemaTracker,
) -> ProcessedDoc:
    """
    Run the full pipeline for a single file.

    Args:
        filename:  original filename (drives format detection)
        raw_bytes: raw file content
        tracker:   shared SchemaTracker instance — updated in place

    Returns:
        ProcessedDoc with all results.
    """
    # ── Step 1: Read ──────────────────────────────────────────────────────────
    try:
        raw_text, tables = read(filename, raw_bytes)
    except Exception as exc:
        log.error("[%s] Read failed: %s", filename, exc)
        return ProcessedDoc(
            filename=filename, raw_text="", tables=[],
            extracted={}, error=str(exc),
        )

    # ── Step 2: Translate ─────────────────────────────────────────────────────
    try:
        text_for_extraction, translated = translate_if_needed(raw_text)
    except Exception as exc:
        log.warning("[%s] Translation failed: %s — using original text.", filename, exc)
        text_for_extraction, translated = raw_text, False

    # ── Step 3: Extract ───────────────────────────────────────────────────────
    try:
        extracted = extract(text_for_extraction)
    except Exception as exc:
        log.error("[%s] Extraction failed: %s", filename, exc)
        return ProcessedDoc(
            filename=filename, raw_text=raw_text, tables=tables,
            extracted={}, translated=translated, error=str(exc),
        )

    # ── Step 4 & 5: Register + align ─────────────────────────────────────────
    tracker.update(extracted)
    aligned = tracker.align(extracted)

    log.info(
        "[%s] Done — %d sections, %d tables, translated=%s",
        filename, len(aligned), len(tables), translated,
    )

    return ProcessedDoc(
        filename=filename,
        raw_text=raw_text,
        tables=tables,
        extracted=aligned,
        translated=translated,
    )


def process_batch(
    files: list[tuple[str, bytes]],
    progress_cb=None,
) -> list[ProcessedDoc]:
    """
    Process a list of (filename, raw_bytes) pairs sequentially.
    A shared SchemaTracker ensures all results share a unified schema.

    Args:
        files:       list of (filename, raw_bytes) tuples
        progress_cb: optional callable(done: int, total: int, filename: str)

    Returns:
        List of ProcessedDoc, one per input file, in order.
    """
    tracker = SchemaTracker()
    results: list[ProcessedDoc] = []
    total   = len(files)

    for i, (filename, raw_bytes) in enumerate(files):
        log.info("Processing %d/%d: %s", i + 1, total, filename)
        doc = process_file(filename, raw_bytes, tracker)
        results.append(doc)

        if progress_cb:
            progress_cb(i + 1, total, filename)

    # Re-align all results to the final unified schema
    # (earlier docs may be missing keys discovered in later docs)
    for doc in results:
        if not doc.error:
            doc.extracted = tracker.align(doc.extracted)

    return results
