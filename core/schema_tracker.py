"""
core/schema_tracker.py
----------------------
Dynamically unify the extraction schemas across multiple documents.

When processing a batch of files, each document may reveal different fields.
The SchemaTracker learns the superset of all keys seen so far and
aligns every document's extraction to that superset, filling gaps with null.

This ensures the final output table has consistent columns regardless of
which fields appeared in each individual document.

Usage:
    tracker = SchemaTracker()
    for doc_data in results:
        tracker.update(doc_data)
    aligned = tracker.align(doc_data)
"""

from __future__ import annotations
import logging

log = logging.getLogger(__name__)


class SchemaTracker:
    """Accumulates field keys across documents and aligns extractions to the superset."""

    def __init__(self) -> None:
        # master_schema: { section: { field_key: None } }
        self._schema: dict[str, dict] = {}

    def update(self, data: dict) -> None:
        """
        Register all section/field keys found in `data` into the master schema.
        Call this for every document before calling align().
        """
        for section, content in data.items():
            if section not in self._schema:
                self._schema[section] = {}

            if isinstance(content, dict):
                for key in content:
                    self._schema[section].setdefault(key, None)

            # Lists (e.g. medications, lab_results) — no field-level alignment needed
            # We store a sentinel so the section key is always present.

    def align(self, data: dict) -> dict:
        """
        Return a copy of `data` aligned to the master schema.
        Every section and field key known from all documents will be present,
        filled with null if absent in this particular document.
        """
        aligned: dict = {}

        for section, known_fields in self._schema.items():
            source = data.get(section)

            if isinstance(known_fields, dict) and known_fields:
                # Dict section — fill every known key
                src_dict = source if isinstance(source, dict) else {}
                aligned[section] = {
                    key: src_dict.get(key) for key in known_fields
                }
            else:
                # List section or scalar — keep as-is from source
                aligned[section] = source

        return aligned

    @property
    def sections(self) -> list[str]:
        return list(self._schema.keys())

    def reset(self) -> None:
        self._schema = {}
