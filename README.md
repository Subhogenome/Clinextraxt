# ClinExtract — Clinical Data Extraction

Upload any clinical document and extract fully structured data in one click.  
Supports prescriptions, lab reports, discharge summaries, clinical notes, and audio recordings.

---

## What it does

1. **Reads** any supported file format — PDF, DOCX, images, audio, XLSX, CSV, JSON, TXT
2. **Translates** Hindi / Devanagari text to English automatically (via Groq LLM)
3. **Extracts** a rich clinical schema using Groq Llama in a single LLM call
4. **Unifies** the schema dynamically across all uploaded documents — every result has the same columns
5. **Exports** the full report as a timestamped JSON file

---

## Project structure

```
clinextract/
├── app.py                    ← Streamlit UI (entry point, UI only)
├── config.py                 ← all env vars & constants
│
├── core/
│   ├── __init__.py
│   ├── reader.py             ← file → (text, tables) for any format
│   ├── extractor.py          ← LLM structured extraction with fixed clinical schema
│   ├── schema_tracker.py     ← dynamic schema unification across documents
│   ├── pipeline.py           ← orchestrates read → translate → extract → align
│   └── exporter.py           ← build JSON report from ProcessedDoc results
│
└── utils/
    ├── __init__.py
    ├── llm.py                ← Groq client (chat, chat_json, transcribe)
    ├── image_enhancer.py     ← Pillow contrast/sharpness boost before OCR
    └── translator.py         ← Hindi detection + Groq-based translation
```

**Dependency rule:** `app.py` → `core/` → `utils/`  
Nothing imports upward. Every `core/` module is independently testable.

---

## Setup

```bash
cd clinextract

python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Add your GROQ_API_KEY

streamlit run app.py
```

---

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | ✅ | — | [console.groq.com](https://console.groq.com) |
| `GROQ_CHAT_MODEL` | ❌ | `llama-3.3-70b-versatile` | Groq chat model |
| `GROQ_AUDIO_MODEL` | ❌ | `whisper-large-v3-turbo` | Groq Whisper model |
| `AZURE_DI_ENDPOINT` | ❌ | — | High-quality OCR. Falls back to pdfplumber without it. |
| `AZURE_DI_KEY` | ❌ | — | Azure Document Intelligence key |

---

## Supported input formats

| Format | Extraction |
|---|---|
| PDF | Azure DI → pdfplumber |
| JPG, PNG, TIFF, BMP | Azure DI (required for images) |
| DOCX | python-docx |
| XLSX / XLS | pandas + openpyxl |
| CSV | pandas |
| TXT / MD | UTF-8 decode |
| JSON | direct parse |
| MP3, WAV, M4A, OGG, FLAC | Groq Whisper |

---

## Extracted schema

| Section | Key fields |
|---|---|
| Document Metadata | type, date, institution, department, reference no |
| Patient Details | name, age, gender, ID, DOB, contact, blood group |
| Clinician Details | name, designation, specialisation, registration no |
| Diagnosis | primary, secondary, ICD codes, stage, duration |
| Medications | name, generic, dose, route, frequency, duration, indication |
| Lab Results | test name, value, unit, reference range, status, date |
| Vitals | BP, pulse, temperature, SpO₂, weight, height, BMI |
| Clinical Notes | free text |
| Follow-Up | next appointment / instructions |
| Allergies | list |
| Immunisations | list |
| Procedures | list |
