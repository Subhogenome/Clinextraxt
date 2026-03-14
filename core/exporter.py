"""
core/exporter.py
----------------
Build the final JSON export report from a list of ProcessedDoc results.

Public API:
    to_report(results) -> dict
    to_json_bytes(results) -> bytes
"""

import json
from datetime import datetime

from core.pipeline import ProcessedDoc


def to_report(results: list[ProcessedDoc]) -> dict:
    """
    Build a structured report dict from processed documents.

    Returns:
        {
          "metadata":  { processed_at, file_count, engine },
          "documents": [ { filename, extracted, translated, error } ]
        }
    """
    return {
        "metadata": {
            "processed_at": datetime.now().isoformat(),
            "file_count":   len(results),
            "engine":       "ClinExtract v1.0 · Groq Llama",
        },
        "documents": [
            {
                "filename":   doc.filename,
                "extracted":  doc.extracted,
                "translated": doc.translated,
                "error":      doc.error or None,
            }
            for doc in results
        ],
    }


def to_json_bytes(results: list[ProcessedDoc]) -> bytes:
    """Serialize the full report to pretty-printed UTF-8 JSON bytes."""
    report = to_report(results)
    return json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
