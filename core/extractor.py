"""
core/extractor.py
-----------------
LLM-based structured extraction from clinical document text.

Extracts a fixed clinical schema covering:
  document_metadata, patient_details, clinician_details,
  diagnosis, medications, lab_results, vitals,
  clinical_notes, follow_up, allergies

Public API:
    extract(text) -> dict
"""

import json
import logging

from config    import MAX_TEXT_CHARS
from utils.llm import chat_json

log = logging.getLogger(__name__)

# ── Extraction schema ─────────────────────────────────────────────────────────
# Sent verbatim inside the LLM prompt so it knows exactly what to return.

_SCHEMA = {
    "document_metadata": {
        "document_type": "prescription|lab_report|discharge_summary|clinical_note|radiology|other",
        "date":          "YYYY-MM-DD or null",
        "institution":   "string or null",
        "department":    "string or null",
        "reference_no":  "string or null",
    },
    "patient_details": {
        "name":          None,
        "age":           None,
        "gender":        None,
        "patient_id":    None,
        "date_of_birth": None,
        "contact":       None,
        "address":       None,
        "blood_group":   None,
    },
    "clinician_details": {
        "name":               None,
        "designation":        None,
        "specialisation":     None,
        "registration_number": None,
        "contact":            None,
        "institution":        None,
    },
    "diagnosis": {
        "primary":   None,
        "secondary": [],
        "icd_codes": [],
        "duration":  None,
        "stage":     None,
    },
    "medications": [
        {
            "name":         None,
            "generic_name": None,
            "dose":         None,
            "route":        None,
            "frequency":    None,
            "duration":     None,
            "indication":   None,
            "instructions": None,
        }
    ],
    "lab_results": [
        {
            "test_name":       None,
            "value":           None,
            "unit":            None,
            "reference_range": None,
            "status":          "normal|abnormal|critical|unknown",
            "date":            None,
        }
    ],
    "vitals": {
        "blood_pressure":    None,
        "pulse":             None,
        "temperature":       None,
        "respiratory_rate":  None,
        "spo2":              None,
        "weight":            None,
        "height":            None,
        "bmi":               None,
    },
    "clinical_notes":  None,
    "follow_up":       None,
    "allergies":       [],
    "immunisations":   [],
    "procedures":      [],
}

_SYSTEM = (
    "You are a precise clinical data extraction engine. "
    "Extract ONLY information that is explicitly present in the document text. "
    "Use null for absent fields — never invent or infer values. "
    "Translate any non-English medical terms to English. "
    "Preserve all numbers, units, and reference ranges exactly as written. "
    "Return ONLY valid JSON — no markdown, no commentary."
)

_PROMPT = """\
Extract all clinical information from the document text below.

Return JSON strictly matching this schema (include ALL keys, use null for absent values):
{schema}

RULES:
1. null means the field was not found — do NOT omit keys.
2. Translate Hindi or other non-English terms to English.
3. Preserve numbers, units, ranges, and drug names exactly.
4. For medications: extract every drug mentioned, even brief references.
5. For lab_results: extract every test result present, including reference ranges.
6. For document_type use the closest match from the allowed enum values.

Document text:
{text}
"""


def extract(text: str) -> dict:
    """
    Run LLM extraction on plain-text clinical document content.

    Args:
        text: Plain text from the document (truncated to MAX_TEXT_CHARS internally).

    Returns:
        Parsed extraction dict matching _SCHEMA.
        Returns {} on LLM failure.
    """
    if not text or not text.strip():
        return {}

    result = chat_json(
        _PROMPT.format(
            schema=json.dumps(_SCHEMA, indent=2),
            text=text[:MAX_TEXT_CHARS],
        ),
        system=_SYSTEM,
        max_tokens=4096,
    )

    return result if isinstance(result, dict) else {}
