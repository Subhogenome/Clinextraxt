"""
app.py
------
ClinExtract — Clinical Data Extraction
Streamlit UI entry point. Contains ONLY UI code.
All reading, translation, extraction, and export logic lives in core/ and utils/.

Run:
    streamlit run app.py

Required env:
    GROQ_API_KEY

Optional env:
    GROQ_CHAT_MODEL       (default: llama-3.3-70b-versatile)
    GROQ_AUDIO_MODEL      (default: whisper-large-v3-turbo)
    AZURE_DI_ENDPOINT     (enables high-quality OCR for PDFs and images)
    AZURE_DI_KEY
"""

from datetime import datetime

import pandas as pd
import streamlit as st

from core.pipeline  import process_batch
from core.exporter  import to_json_bytes
from config         import SUPPORTED_UPLOAD_TYPES

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ClinExtract · Clinical Data Extraction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏥 ClinExtract")
    st.caption("Clinical Data Extraction")
    st.divider()

    st.markdown("**Supported formats**")
    st.markdown(
        "| Format | Method |\n"
        "|--------|--------|\n"
        "| PDF | Azure DI / pdfplumber |\n"
        "| Images (JPG, PNG, TIFF) | Azure DI |\n"
        "| DOCX | python-docx |\n"
        "| XLSX / CSV | pandas |\n"
        "| TXT / JSON | direct |\n"
        "| MP3, WAV, M4A | Groq Whisper |"
    )
    st.divider()
    st.markdown("**Extracted fields**")
    st.markdown(
        "- 🗂️ Document metadata\n"
        "- 👤 Patient details\n"
        "- 🩺 Clinician details\n"
        "- 🔍 Diagnosis (ICD codes)\n"
        "- 💊 Medications\n"
        "- 🔬 Lab results\n"
        "- ❤️ Vitals\n"
        "- 📋 Clinical notes\n"
        "- ⚠️ Allergies & procedures"
    )
    st.divider()
    st.caption("Model: Llama 3.3 70B · Groq")


# ── Section display config ────────────────────────────────────────────────────
_SECTION_META: dict[str, tuple[str, str]] = {
    "document_metadata":  ("🗂️", "Document Metadata"),
    "patient_details":    ("👤", "Patient Details"),
    "clinician_details":  ("🩺", "Clinician Details"),
    "diagnosis":          ("🔍", "Diagnosis"),
    "medications":        ("💊", "Medications"),
    "lab_results":        ("🔬", "Lab Results"),
    "vitals":             ("❤️", "Vitals"),
    "clinical_notes":     ("📋", "Clinical Notes"),
    "follow_up":          ("📅", "Follow-Up"),
    "allergies":          ("⚠️", "Allergies"),
    "immunisations":      ("💉", "Immunisations"),
    "procedures":         ("🔧", "Procedures"),
}

_FILE_ICONS: dict[str, str] = {
    "pdf": "📄", "jpg": "🖼️", "jpeg": "🖼️", "png": "🖼️", "tiff": "🖼️", "bmp": "🖼️",
    "docx": "📝", "xlsx": "📊", "csv": "📊",
    "txt": "📃", "json": "🗂️",
    "mp3": "🎵", "wav": "🎵", "m4a": "🎵", "ogg": "🎵", "flac": "🎵",
}

def _file_icon(filename: str) -> str:
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    return _FILE_ICONS.get(ext, "📁")


# ── Section renderer ──────────────────────────────────────────────────────────

def _render_section(section_key: str, content) -> None:
    """Render a single extracted section with appropriate layout."""
    icon, title = _SECTION_META.get(section_key, ("📁", section_key.replace("_", " ").title()))
    st.subheader(f"{icon} {title}")

    if content is None:
        st.caption("Not found in this document.")
        return

    # List of dicts (medications, lab_results) → DataFrame
    if isinstance(content, list):
        if not content:
            st.caption("None recorded.")
            return
        if isinstance(content[0], dict):
            df = pd.DataFrame(content)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            for item in content:
                if item:
                    st.markdown(f"- {item}")
        return

    # Dict (patient_details, vitals, etc.) → key-value table
    if isinstance(content, dict):
        rows = [
            {
                "Field": k.replace("_", " ").title(),
                "Value": str(v) if v is not None else "—",
            }
            for k, v in content.items()
        ]
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        return

    # Scalar (clinical_notes, follow_up)
    st.info(str(content))


# ── Header ────────────────────────────────────────────────────────────────────
st.title("🏥 ClinExtract — Clinical Data Extraction")
st.write(
    "Upload any clinical document — prescription, lab report, discharge summary, "
    "clinical note, radiology report, or audio recording — "
    "and extract fully structured data instantly."
)

c1, c2, c3 = st.columns(3)
c1.metric("LLM",   "Llama 3.3 70B")
c2.metric("Audio", "Groq Whisper")
c3.metric("OCR",   "Azure DI (opt.)")
st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Upload
# ══════════════════════════════════════════════════════════════════════════════
st.header("Step 1 · Upload Documents")

uploaded = st.file_uploader(
    "Drop one or more clinical files here",
    accept_multiple_files=True,
    type=SUPPORTED_UPLOAD_TYPES,
)

if uploaded:
    st.success(f"✅ {len(uploaded)} file(s) ready:")
    for f in uploaded:
        st.write(f"{_file_icon(f.name)}  `{f.name}`  —  {f.size // 1024} KB")

st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Extract
# ══════════════════════════════════════════════════════════════════════════════
st.header("Step 2 · Run Extraction")

run_btn = st.button(
    "⚡ Extract Clinical Data",
    type="primary",
    disabled=not uploaded,
)

if uploaded and run_btn:

    # Collect (filename, bytes) pairs
    files_to_process: list[tuple[str, bytes]] = []
    for f in uploaded:
        f.seek(0)
        files_to_process.append((f.name, f.read()))

    progress_bar  = st.progress(0, text="Starting…")
    status_text   = st.empty()
    total         = len(files_to_process)

    def _on_progress(done: int, total: int, filename: str) -> None:
        progress_bar.progress(done / total, text=f"Processed {done}/{total}")
        status_text.caption(f"✅ {filename}")

    with st.spinner("Extracting…"):
        results = process_batch(files_to_process, progress_cb=_on_progress)

    progress_bar.empty()
    status_text.empty()

    st.session_state["results"] = results
    st.success(f"✅ Processed {len(results)} file(s).")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Results
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.get("results"):
    results = st.session_state["results"]

    st.divider()
    st.header("Step 3 · Results")

    # ── Summary metrics ───────────────────────────────────────────────────────
    total_fields = sum(
        len(v) if isinstance(v, dict) else 0
        for doc in results
        for v in doc.extracted.values()
    )
    total_tables    = sum(len(doc.tables) for doc in results)
    total_audio     = sum(
        1 for doc in results
        if doc.filename.lower().rsplit(".", 1)[-1] in {"mp3","wav","m4a","ogg","flac"}
    )
    total_translated = sum(1 for doc in results if doc.translated)
    total_errors     = sum(1 for doc in results if doc.error)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Documents",        len(results))
    c2.metric("Fields extracted", total_fields)
    c3.metric("Tables parsed",    total_tables)
    c4.metric("Translated",       total_translated)
    c5.metric("Errors",           total_errors)

    # ── Download ──────────────────────────────────────────────────────────────
    st.download_button(
        "⬇️ Download Full JSON Report",
        data=to_json_bytes(results),
        file_name=f"clinextract_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
    )

    st.divider()

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4 — Document Explorer
    # ══════════════════════════════════════════════════════════════════════════
    st.header("Step 4 · Document Explorer")

    for doc in results:
        badge = "🎵" if doc.translated else ""
        if doc.translated:
            badge = "🌐"
        label = f"{_file_icon(doc.filename)} {doc.filename} {badge}"

        with st.expander(label, expanded=True):

            # Error state
            if doc.error:
                st.error(f"Processing failed: {doc.error}")
                continue

            tab_data, tab_raw, tab_tables = st.tabs(
                ["📋 Structured Data", "📃 Raw Text", "📊 Tables"]
            )

            # ── Structured data ───────────────────────────────────────────────
            with tab_data:
                if doc.translated:
                    st.info("🌐 Source text was translated from Hindi/Devanagari before extraction.")

                if doc.extracted:
                    for section_key, content in doc.extracted.items():
                        _render_section(section_key, content)
                        st.divider()
                else:
                    st.info("No structured data could be extracted.")

            # ── Raw text ──────────────────────────────────────────────────────
            with tab_raw:
                audio_exts = {"mp3", "wav", "m4a", "ogg", "flac"}
                if doc.filename.lower().rsplit(".", 1)[-1] in audio_exts:
                    st.info("🎵 Content below is an audio transcript.")
                st.text_area(
                    "Extracted text",
                    value=doc.raw_text[:8_000],
                    height=300,
                    key=f"raw_{doc.filename}",
                )
                if len(doc.raw_text) > 8_000:
                    st.caption(
                        f"Showing first 8,000 of {len(doc.raw_text):,} chars. "
                        "Download the JSON report for the full text."
                    )

            # ── Tables ────────────────────────────────────────────────────────
            with tab_tables:
                if doc.tables:
                    for tbl in doc.tables:
                        st.write(f"**{tbl['name']}**")
                        rows = tbl.get("rows", [])
                        if rows:
                            try:
                                df = pd.DataFrame(rows[1:], columns=rows[0]) if len(rows) > 1 else pd.DataFrame(rows)
                                st.dataframe(df, use_container_width=True)
                            except Exception:
                                st.write(rows)
                else:
                    st.info("No tables detected in this document.")
