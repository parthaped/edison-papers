"""
Edison Papers — AI Transcription Review App

Human-in-the-loop review UI for newly transcribed documents (no ground truth).
New document images + metadata are transcribed off-app by the chosen model
(currently the docTR + Qwen hybrid, intended to run on Amarel HPC). The HPC job
drops result JSON into app/inbox/, where a human reviewer corrects, annotates,
and approves it. Reviewed output is saved to app/reviewed/ as JSON (and can later
map to a database row).

This module only provides the review UI. It does not run any transcription
pipeline; pipeline/provenance fields are surfaced as hooks for future wiring.

Usage (from the app/ folder): streamlit run review_app.py
"""

import base64
import json
import urllib.request
from pathlib import Path
from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).resolve().parent.parent
INBOX_DIR = BASE / "app" / "inbox"
REVIEWED_DIR = BASE / "app" / "reviewed"
IMG_DIR = BASE / "data" / "raw" / "volume_09" / "images"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FAVICON_PATH = ASSETS_DIR / "favicon.png"


def _logo_data_uri() -> str:
    """Return the brand mark (phonograph) as a base64 data URI for inline HTML."""
    try:
        b64 = base64.b64encode(FAVICON_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return ""


LOGO_URI = _logo_data_uri()

IIIF_BASE = "https://edisondigital.rutgers.edu/iiif/2"
IIIF_DOC_BASE = "https://edisondigital.rutgers.edu/document"

# Canonical challenge-tag vocabulary (technical plan §6.4 + benchmark ground truth).
# These labels build the training dataset, so reviewers curate them per document.
CHALLENGE_TAGS: list[str] = [
    "handwriting",
    "typed",
    "marginal_note",
    "faded",
    "crossout",
    "insertion",
    "table",
    "long_document",
]

# Human-readable hints shown in the tag editor.
CHALLENGE_TAG_HELP: dict[str, str] = {
    "handwriting": "Handwritten text",
    "typed": "Typewritten / printed text",
    "marginal_note": "Notes written in the margin",
    "faded": "Faded, smudged, or low-contrast ink",
    "crossout": "Crossed-out or deleted text",
    "insertion": "Inserted or interlined text",
    "table": "Tabular / columnar content",
    "long_document": "Multi-page or lengthy document",
}

st.set_page_config(
    page_title="Edison Papers",
    layout="wide",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else "📜",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* ── Page & sidebar surfaces ── */
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: #f5f5f7 !important;
    }

    section[data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 1px solid #d2d2d7 !important;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
    }

    /* ── Typography ── */
    html, body, [data-testid="stAppViewContainer"] {
        font-family: -apple-system, "SF Pro Text", "Inter", sans-serif;
        color: #1d1d1f;
    }

    .stApp, .stApp p, .stMarkdown, .stMarkdown p, .stMarkdown li,
    .stRadio, .stSelectbox, .stTextInput, .stCheckbox, .stCaption,
    [data-testid="stWidgetLabel"], [data-testid="stMarkdownContainer"] {
        font-family: -apple-system, "SF Pro Text", "Inter", sans-serif;
    }

    /* Keep Material icon ligatures rendering as glyphs, not literal text */
    [data-testid="stIconMaterial"],
    span[data-testid="stIconMaterial"],
    .material-symbols-rounded, .material-symbols-outlined, .material-icons {
        font-family: 'Material Symbols Rounded',
                     'Material Symbols Outlined',
                     'Material Icons' !important;
    }

    h1, h2, h3, h4 { color: #1d1d1f; }

    /* ── Status pills ── */
    .ep-pill {
        display: inline-flex;
        align-items: center;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.2px;
        font-family: -apple-system, "SF Pro Text", "Inter", sans-serif;
    }

    .ep-pill-pending  { background: #f0f0f5; color: #6e6e73; border: 1px solid #d2d2d7; }
    .ep-pill-approved { background: #d1fae5; color: #065f46; border: 1px solid #a7f3d0; }
    .ep-pill-flagged  { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
    .ep-pill-rejected { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }

    /* ── Challenge tags ── */
    .ep-tag {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 500;
        background: #eef2fb;
        color: #2a4c86;
        border: 1px solid #d6e2f7;
        margin: 2px 2px 2px 0;
        font-family: -apple-system, "SF Pro Text", "Inter", sans-serif;
    }
    .ep-tag-empty {
        background: #f5f5f7;
        color: #9a9aa0;
        border: 1px dashed #d2d2d7;
        font-style: italic;
    }

    /* ── Section label ── */
    .ep-section {
        font-size: 10px;
        font-weight: 600;
        color: #6e6e73;
        text-transform: uppercase;
        letter-spacing: 0.9px;
        margin: 14px 0 6px 0;
        font-family: -apple-system, "SF Pro Text", "Inter", sans-serif;
    }

    /* ── Document header card ── */
    .ep-doc-header {
        background: #ffffff;
        border: 1px solid #d2d2d7;
        border-radius: 14px;
        padding: 16px 20px;
        margin-bottom: 14px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }

    .ep-doc-id {
        font-size: 20px;
        font-weight: 700;
        color: #1d1d1f;
        letter-spacing: -0.3px;
        line-height: 1.2;
        font-family: -apple-system, "SF Pro Display", "Inter", sans-serif;
    }

    .ep-doc-title {
        font-size: 13px;
        color: #6e6e73;
        margin-top: 3px;
        font-family: -apple-system, "SF Pro Text", "Inter", sans-serif;
    }

    /* ── Document info band ── */
    .ep-quality-band {
        background: #ffffff;
        border: 1px solid #d2d2d7;
        border-radius: 10px;
        padding: 10px 14px;
        display: flex;
        gap: 20px;
        align-items: center;
        margin-bottom: 12px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }

    .ep-quality-item {
        display: flex;
        flex-direction: column;
        align-items: center;
    }

    .ep-quality-num {
        font-size: 20px;
        font-weight: 700;
        line-height: 1;
    }

    .ep-quality-lbl {
        font-size: 10px;
        font-weight: 500;
        color: #6e6e73;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 2px;
    }

    /* ── Action buttons ── */
    .stButton > button,
    .stDownloadButton > button {
        font-family: -apple-system, "SF Pro Text", "Inter", sans-serif !important;
        font-size: 13.5px !important;
        font-weight: 560 !important;
        letter-spacing: -0.1px !important;
        border-radius: 10px !important;
        transition: background 0.15s ease, border-color 0.15s ease,
                    box-shadow 0.15s ease, transform 0.06s ease !important;
        height: 42px !important;
        gap: 6px !important;
    }
    .stButton > button:active,
    .stDownloadButton > button:active { transform: translateY(0.5px) !important; }

    /* Primary — Approve */
    [data-testid="stBaseButton-primary"] > button,
    .stButton > button[kind="primary"] {
        background: #0066cc !important;
        border: 1px solid #0066cc !important;
        color: #ffffff !important;
        box-shadow: 0 1px 2px rgba(0,102,204,0.25) !important;
    }
    [data-testid="stBaseButton-primary"] > button:hover,
    .stButton > button[kind="primary"]:hover {
        background: #0a6fd6 !important;
        border-color: #0a6fd6 !important;
        box-shadow: 0 2px 8px rgba(0,102,204,0.28) !important;
    }

    /* Secondary — neutral surface */
    .stButton > button[kind="secondary"],
    .stDownloadButton > button {
        background: #ffffff !important;
        border: 1px solid #d2d2d7 !important;
        color: #1d1d1f !important;
        box-shadow: 0 1px 1.5px rgba(0,0,0,0.04) !important;
    }
    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button:hover {
        border-color: #b9b9c0 !important;
        background: #fafafc !important;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06) !important;
    }

    /* Semantic accents (targeted via st-key-* container classes) */
    .st-key-btn_flag button:hover {
        border-color: #f5a623 !important;
        color: #9a6200 !important;
        background: #fff8ec !important;
    }
    .st-key-btn_reject button:hover {
        border-color: #ff453a !important;
        color: #c4271f !important;
        background: #fff1f0 !important;
    }
    .st-key-btn_reset button {
        border-color: transparent !important;
        background: transparent !important;
        color: #6e6e73 !important;
        box-shadow: none !important;
    }
    .st-key-btn_reset button:hover {
        background: #f0f0f3 !important;
        color: #1d1d1f !important;
        box-shadow: none !important;
    }

    /* Crisp Material icon sizing inside buttons */
    .stButton button [data-testid="stIconMaterial"],
    .stDownloadButton button [data-testid="stIconMaterial"] {
        font-size: 18px !important;
    }

    /* ── Input fields ── */
    .stTextInput input,
    .stTextInput div[data-baseweb="input"] {
        background: #ffffff !important;
        border-radius: 8px !important;
        font-family: -apple-system, "SF Pro Text", "Inter", sans-serif !important;
        font-size: 13px !important;
        color: #1d1d1f !important;
    }

    .stTextInput div[data-baseweb="input"] {
        border: 1px solid #d2d2d7 !important;
    }

    .stTextInput input::placeholder { color: #a1a1a6 !important; }

    .stTextInput div[data-baseweb="input"]:focus-within {
        border-color: #0066cc !important;
        box-shadow: 0 0 0 3px rgba(0, 102, 204, 0.12) !important;
    }

    /* ── Checkbox / radio / widget labels ── */
    .stCheckbox label, .stCheckbox label p,
    .stRadio label, .stRadio label p,
    [data-testid="stWidgetLabel"] p {
        color: #1d1d1f !important;
    }

    /* ── Selectbox / radio / divider ── */
    .stSelectbox > div > div {
        background: #ffffff !important;
        border: 1px solid #d2d2d7 !important;
        border-radius: 8px !important;
    }

    hr { border-color: #d2d2d7 !important; }

    /* ── Expander ── */
    .stExpander {
        background: #ffffff !important;
        border: 1px solid #d2d2d7 !important;
        border-radius: 12px !important;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important;
    }

    details summary {
        font-size: 13px !important;
        font-weight: 600 !important;
        color: #3a3a3c !important;
    }

    /* ── Toast ── */
    div[data-testid="stToast"] {
        background: #1d1d1f !important;
        color: #ffffff !important;
        border-radius: 12px !important;
    }

    /* ── Streamlit metric widget ── */
    div[data-testid="stMetric"] {
        background: #ffffff !important;
        border: 1px solid #d2d2d7 !important;
        border-radius: 10px !important;
        padding: 10px 14px !important;
    }

    div[data-testid="stMetricValue"] {
        font-size: 22px !important;
        font-weight: 700 !important;
        color: #1d1d1f !important;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 11px !important;
        font-weight: 500 !important;
        color: #6e6e73 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.5px !important;
    }

    /* ── Pipeline info mono details ── */
    .ep-pipeline-row {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        font-size: 12px;
        color: #3a3a3c;
        font-family: -apple-system, "SF Pro Text", "Inter", sans-serif;
    }

    .ep-pipeline-item {
        display: flex;
        flex-direction: column;
        gap: 2px;
    }

    .ep-pipeline-key {
        font-size: 10px;
        font-weight: 600;
        color: #6e6e73;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .ep-pipeline-val {
        font-size: 13px;
        color: #1d1d1f;
        font-weight: 500;
    }

    /* ── Radio ── */
    .stRadio > label {
        font-size: 12px !important;
        color: #6e6e73 !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.5px !important;
    }

    /* ── Info / warning blocks ── */
    .stAlert {
        border-radius: 10px !important;
        font-size: 13px !important;
    }

    /* ── Hide default Streamlit branding ── */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }

    /* ════════════════════════════════════════════════════════════════════
       Workbench shell — app bar, segmented nav, sidebar queue, footer.
       Design language references: Linear (top bar + muted palette),
       Vercel (neutral card system), GitHub (tabbed nav with counts),
       Transkribus / FromThePage (document review workbench layout).
       ════════════════════════════════════════════════════════════════════ */
    :root {
        --ep-line: #e4e4ea;
        --ep-ink: #1d1d1f;
        --ep-muted: #6e6e73;
        --ep-blue: #0066cc;
        --ep-bg: #f4f5f7;
    }

    [data-testid="stAppViewContainer"], .stApp { background: var(--ep-bg) !important; }

    /* Reclaim the empty top space and widen the workspace */
    [data-testid="stMainBlockContainer"] {
        padding-top: 0 !important;
        padding-left: 2.75rem !important;
        padding-right: 2.75rem !important;
        max-width: 1520px !important;
    }

    /* ── Top app bar ── */
    .ep-appbar {
        position: sticky; top: 0; z-index: 100;
        margin: 0 -2.75rem 20px -2.75rem;
        padding: 12px 2.75rem;
        display: flex; align-items: center; justify-content: space-between;
        flex-wrap: wrap; gap: 10px 28px;
        background: rgba(255,255,255,0.80);
        backdrop-filter: saturate(180%) blur(18px);
        -webkit-backdrop-filter: saturate(180%) blur(18px);
        border-bottom: 1px solid var(--ep-line);
    }
    .ep-brand { display: flex; align-items: center; gap: 12px; }
    .ep-logo {
        width: 36px; height: 36px; border-radius: 10px;
        background: #fff; border: 1px solid var(--ep-line);
        display: flex; align-items: center; justify-content: center;
        overflow: hidden;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .ep-logo img { width: 100%; height: 100%; object-fit: contain; padding: 4px; }
    .ep-brand-name { font-size: 16px; font-weight: 700; letter-spacing: -0.3px; color: var(--ep-ink); line-height: 1.15; }
    .ep-brand-sub { font-size: 10.5px; font-weight: 600; color: var(--ep-muted); text-transform: uppercase; letter-spacing: 0.8px; }
    .ep-appbar-right { display: flex; align-items: center; gap: 22px; }
    .ep-stat { text-align: right; line-height: 1.1; }
    .ep-stat .n { font-size: 16px; font-weight: 700; color: var(--ep-ink); }
    .ep-stat .l { font-size: 9.5px; font-weight: 600; color: var(--ep-muted); text-transform: uppercase; letter-spacing: 0.6px; }
    .ep-stat-div { width: 1px; height: 26px; background: var(--ep-line); }
    .ep-reviewer { display: flex; align-items: center; gap: 8px; padding: 4px 13px 4px 4px; border: 1px solid var(--ep-line); border-radius: 999px; background: #fff; }
    .ep-avatar { width: 26px; height: 26px; border-radius: 50%; background: #e7eef9; color: #0066cc; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 12px; }
    .ep-reviewer-name { font-size: 12.5px; font-weight: 600; color: var(--ep-ink); }

    /* ── Status nav → segmented tab strip ── */
    [class*="st-key-nav_"] button {
        background: transparent !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        color: #3a3a3c !important;
        min-height: 38px !important;
        height: auto !important;
        padding: 6px 8px !important;
        font-size: 12.5px !important;
        font-weight: 550 !important;
        line-height: 1.2 !important;
        border-radius: 9px !important;
        overflow: hidden !important;
    }
    [class*="st-key-nav_"] button:hover {
        background: #ececef !important;
        border-color: transparent !important;
        color: var(--ep-ink) !important;
    }
    [class*="st-key-nav_"] button[kind="primary"] {
        background: #e9f1fe !important;
        border: 1px solid #cfe1fb !important;
        color: var(--ep-blue) !important;
        box-shadow: none !important;
    }
    /* Wrap tab labels at spaces only — never break mid-word, never spill the box */
    [class*="st-key-nav_"] button, [class*="st-key-nav_"] button * {
        white-space: normal !important;
        overflow-wrap: normal !important;
        word-break: keep-all !important;
    }
    [class*="st-key-nav_"] button [data-testid="stIconMaterial"] { font-size: 16px !important; }
    .ep-brand-sub, .ep-stat .l, .ep-stat .n, .ep-reviewer-name { white-space: nowrap; }

    /* ── Login screen ── */
    .ep-login-card { text-align: center; margin: 0 auto 22px auto; }
    .ep-login-logo {
        width: 76px; height: 76px; border-radius: 18px; margin: 0 auto 14px auto;
        background: #fff; border: 1px solid var(--ep-line);
        display: flex; align-items: center; justify-content: center;
        overflow: hidden;
        box-shadow: 0 4px 14px rgba(0,0,0,0.08);
    }
    .ep-login-logo img { width: 100%; height: 100%; object-fit: contain; padding: 8px; }
    .ep-login-title { font-size: 24px; font-weight: 700; letter-spacing: -0.4px; color: var(--ep-ink); }
    .ep-login-sub { font-size: 12px; font-weight: 600; color: var(--ep-muted); text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
    .ep-login-panel {
        background: #fff; border: 1px solid var(--ep-line); border-radius: 16px;
        padding: 8px 22px 18px 22px; box-shadow: 0 8px 30px rgba(0,0,0,0.06);
    }

    /* ── Sidebar → workbench queue panel ── */
    section[data-testid="stSidebar"] {
        background: #fbfbfd !important;
        border-right: 1px solid var(--ep-line) !important;
    }
    .ep-side-title {
        font-size: 11px; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.8px; color: var(--ep-muted); margin: 2px 0 10px 2px;
    }

    /* Queue list rows */
    [class*="st-key-q_"] button {
        justify-content: flex-start !important;
        text-align: left !important;
        background: #ffffff !important;
        border: 1px solid var(--ep-line) !important;
        color: var(--ep-ink) !important;
        height: auto !important; min-height: 40px !important;
        padding: 8px 12px !important;
        font-weight: 550 !important;
        box-shadow: none !important;
        border-radius: 10px !important;
    }
    [class*="st-key-q_"] button:hover { border-color: #b9c6dd !important; background: #f7f9fc !important; }
    [class*="st-key-q_"] button[kind="primary"] {
        background: #e9f1fe !important;
        border: 1px solid #9cc2f5 !important;
        color: var(--ep-blue) !important;
        box-shadow: inset 3px 0 0 var(--ep-blue) !important;
    }

    /* ── Footer ── */
    .ep-footer {
        margin: 28px -2.75rem 0 -2.75rem;
        padding: 16px 2.75rem 24px 2.75rem;
        border-top: 1px solid var(--ep-line);
        display: flex; align-items: center; justify-content: space-between;
        font-size: 12px; color: var(--ep-muted);
    }
    .ep-footer a { color: var(--ep-blue); text-decoration: none; }

    /* Unify card borders with the lighter line token */
    .ep-doc-header, .ep-quality-band, .stExpander { border-color: var(--ep-line) !important; }
</style>
""",
    unsafe_allow_html=True,
)


# ── Data Loading ──────────────────────────────────────────────────────────────


def load_inbox() -> list[dict]:
    """Load all documents pending review from inbox/."""
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    docs = []
    for f in sorted(INBOX_DIR.glob("*.json")):
        docs.append(json.loads(f.read_text(encoding="utf-8")))
    return docs


def load_reviewed() -> dict[str, str]:
    """Return mapping of doc_id -> status for all reviewed docs."""
    REVIEWED_DIR.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    for f in REVIEWED_DIR.glob("*.json"):
        if f.name == "review_index.json":
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            status[d.get("document_id", f.stem)] = d.get("status", "pending")
        except Exception:
            pass
    return status


def build_review_record(
    doc: dict,
    reviewed_text: str,
    status: str,
    notes: str = "",
    metadata_suggestions: dict | None = None,
    tags: list[str] | None = None,
) -> dict:
    """Build a human-review record in the Stage 5 output schema."""
    doc_id = doc.get("document_id", doc.get("id", "unknown"))
    now = datetime.now().isoformat()
    challenge_tags = tags if tags is not None else doc.get("known_challenges", [])

    # Stage 5 schema — backward-compatible superset of the original
    return {
        "document_id": doc_id,
        # dataset labels — reviewer-curated challenge tags for future training
        "known_challenges": challenge_tags,
        # review block (Stage 5)
        "review": {
            "status": status,
            "reviewer": "human",
            "reviewed_text": reviewed_text,
            "review_notes": notes,
            "review_date": now,
        },
        # transcription provenance hooks (Stage 5 pipeline_info)
        "source": {
            "method": doc.get("method", ""),
            "model": doc.get("model", ""),
            "prompt_version": doc.get("prompt_version", ""),
            "run_date": doc.get("run_date", ""),
        },
        # raw pipeline outputs — populated when pipeline writes them (Stage 5)
        "transcription": {
            "raw_ocr": doc.get("raw_ocr", ""),
            "raw_htr": doc.get("raw_htr", ""),
            "raw_vlm": doc.get("raw_vlm", ""),
            "selected_text": doc.get("prediction", ""),
            "uncertain_words": doc.get("uncertain_words", []),
            "marginal_notes": doc.get("marginal_notes", []),
            "page_refs": doc.get("page_refs", []),
        },
        # metadata suggestions (Stage 5 — editable by reviewer)
        "metadata_suggestions": metadata_suggestions or {},
        # flat fields kept for backward compatibility
        "reviewed_text": reviewed_text,
        "original_prediction": doc.get("prediction", ""),
        "status": status,
        "reviewer": "human",
        "review_notes": notes,
        "review_date": now,
        "metadata": doc.get("metadata", {}),
    }


def save_review(
    doc: dict,
    reviewed_text: str,
    status: str,
    notes: str = "",
    metadata_suggestions: dict | None = None,
    tags: list[str] | None = None,
) -> Path:
    """Persist a human review to app/reviewed/ as JSON. Returns the file path."""
    REVIEWED_DIR.mkdir(parents=True, exist_ok=True)
    doc_id = doc.get("document_id", doc.get("id", "unknown"))
    record = build_review_record(
        doc, reviewed_text, status, notes, metadata_suggestions, tags
    )
    out_path = REVIEWED_DIR / f"{doc_id}.json"
    out_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_path


# ── IIIF Image Fetching ───────────────────────────────────────────────────────


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_manifest(doc_id: str) -> dict | None:
    """Fetch and cache the IIIF manifest for a document ID."""
    url = f"{IIIF_BASE}/{doc_id}/manifest"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def get_image_urls(doc_id: str) -> list[str]:
    """Return a list of full-resolution image URLs from the IIIF manifest.

    Falls back to local files, then returns an empty list.
    """
    # 1. Try local files first
    local: list[str] = []
    p = IMG_DIR / f"{doc_id}.jpg"
    if p.exists():
        local.append(str(p))
    if local:
        return local

    # 2. IIIF manifest — full-resolution page images for the deep-zoom viewer
    manifest = fetch_manifest(doc_id)
    if manifest:
        urls: list[str] = []
        try:
            canvases = manifest["sequences"][0]["canvases"]
            for canvas in canvases:
                # Prefer full-resolution original for a readable document viewer
                img_id = canvas["images"][0]["resource"]["@id"]
                urls.append(img_id)
        except (KeyError, IndexError):
            pass
        if urls:
            return urls

    return []


# ── Unified viewer component (IIIF source + editable transcription) ─────────
_FRONTEND_DIR = Path(__file__).parent / "frontend"
_unified_viewer = components.declare_component(
    "iiif_review_viewer", path=str(_FRONTEND_DIR)
)


def render_unified_viewer(
    doc_id: str,
    image_urls: list[str],
    prediction: str,
    height: int = 720,
    version: int = 0,
) -> tuple[str, str]:
    """Render the source image and editable transcription inside a single
    embedding. Returns the (edited_text, review_notes) entered by the reviewer.

    ``version`` is part of the component key; bumping it remounts the viewer to
    discard edits and restore the original prediction (used by Reset).
    """
    value = _unified_viewer(
        doc_id=doc_id,
        image_urls=image_urls,
        prediction=prediction,
        height=height,
        key=f"viewer_{doc_id}_{version}",
        default={"text": prediction, "notes": ""},
    )
    if isinstance(value, dict):
        return value.get("text", prediction), value.get("notes", "")
    return prediction, ""


def get_manifest_metadata(doc_id: str) -> dict:
    """Extract structured metadata from the IIIF manifest for pre-filling."""
    manifest = fetch_manifest(doc_id)
    if not manifest:
        return {}

    fields: dict = {}
    for item in manifest.get("metadata", []):
        label = item.get("label", "")
        value = item.get("value", "")
        if label == "Author":
            fields["author"] = value
        elif label == "Recipient":
            fields["recipient"] = value
        elif label == "Date":
            fields["date"] = value
        elif label == "Subject":
            fields["subject"] = value if isinstance(value, list) else [value]
        elif label == "Editor's Notes":
            fields["editors_notes"] = value
        elif label == "Microfilm ID":
            fields["microfilm_id"] = value
        elif label == "Title":
            fields["title"] = value

    return fields


# ── Authentication ──────────────────────────────────────────────────────────


def render_login() -> None:
    """Render a simple sign-in screen. Gates access to the workbench."""
    # Hide the (empty) sidebar on the login screen
    st.markdown(
        '<style>section[data-testid="stSidebar"]{display:none !important;}</style>',
        unsafe_allow_html=True,
    )

    st.markdown('<div style="height:9vh"></div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.1, 1])
    with mid:
        st.markdown(
            f"""
            <div class="ep-login-card">
              <div class="ep-login-logo"><img src="{LOGO_URI}" alt="Edison Papers" /></div>
              <div class="ep-login-title">Edison Papers</div>
              <div class="ep-login-sub">Transcription Workbench</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.container():
            with st.form("login_form", clear_on_submit=False):
                username = st.text_input("Username", placeholder="reviewer")
                password = st.text_input(
                    "Password", type="password", placeholder="••••••••"
                )
                submitted = st.form_submit_button(
                    "Sign in", type="primary", use_container_width=True
                )

            if submitted:
                if username.strip() and password.strip():
                    st.session_state.authenticated = True
                    st.session_state.username = username.strip()
                    st.rerun()
                else:
                    st.error("Enter a username and password to continue.")

        st.caption("Demo access — any username and password will sign you in.")


# ── Main App ──────────────────────────────────────────────────────────────────


def main() -> None:
    if not st.session_state.get("authenticated"):
        render_login()
        return

    inbox = load_inbox()
    reviewed = load_reviewed()

    def status_of(d: dict) -> str:
        return reviewed.get(d.get("document_id", d.get("id")), "pending")

    total = len(inbox)
    counts = {
        "Pending": sum(1 for d in inbox if status_of(d) == "pending"),
        "Approved": sum(1 for d in inbox if status_of(d) == "approved"),
        "Flagged": sum(1 for d in inbox if status_of(d) == "flagged"),
        "Rejected": sum(1 for d in inbox if status_of(d) == "rejected"),
        "All": total,
    }

    if "nav_filter" not in st.session_state:
        st.session_state.nav_filter = "Pending"

    # ── Top app bar ────────────────────────────────────────────────────────
    username = st.session_state.get("username", "Reviewer")
    initial = (username[:1] or "R").upper()
    st.markdown(
        f"""
        <div class="ep-appbar">
          <div class="ep-brand">
            <div class="ep-logo"><img src="{LOGO_URI}" alt="Edison Papers" /></div>
            <div>
              <div class="ep-brand-name">Edison Papers</div>
              <div class="ep-brand-sub">Transcription Workbench</div>
            </div>
          </div>
          <div class="ep-appbar-right">
            <div class="ep-stat"><div class="n">{counts['Pending']}</div><div class="l">In Queue</div></div>
            <div class="ep-stat-div"></div>
            <div class="ep-stat"><div class="n">{counts['Approved']}</div><div class="l">Approved</div></div>
            <div class="ep-stat-div"></div>
            <div class="ep-stat"><div class="n">{total}</div><div class="l">Total</div></div>
            <div class="ep-reviewer">
              <div class="ep-avatar">{initial}</div>
              <div class="ep-reviewer-name">{username}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Top navigation bar — traverse documents by review state ────────────
    nav_items = [
        ("Pending", "Reviewing", ":material/rate_review:"),
        ("Approved", "Approved", ":material/check_circle:"),
        ("Flagged", "Flagged", ":material/flag:"),
        ("Rejected", "Rejected", ":material/cancel:"),
        ("All", "All", ":material/inbox:"),
    ]
    nav_cols = st.columns(len(nav_items))
    for col, (key, label, icon) in zip(nav_cols, nav_items):
        is_active = st.session_state.nav_filter == key
        if col.button(
            f"{label} · {counts[key]}",
            icon=icon,
            type="primary" if is_active else "secondary",
            use_container_width=True,
            key=f"nav_{key}",
        ):
            st.session_state.nav_filter = key
            st.session_state.selected_idx = 0
            st.rerun()

    filter_status = st.session_state.nav_filter

    if not inbox:
        st.info("No documents in inbox. Add pipeline output JSON to `app/inbox/`.")
        return

    # Documents in the active view
    filtered: list[tuple[dict, str]] = [
        (d, status_of(d))
        for d in inbox
        if filter_status == "All" or filter_status.lower() == status_of(d)
    ]

    if "selected_idx" not in st.session_state:
        st.session_state.selected_idx = 0
    if st.session_state.selected_idx >= len(filtered):
        st.session_state.selected_idx = 0

    # ── Sidebar — workbench queue panel ────────────────────────────────────
    with st.sidebar:
        st.markdown(
            f'<div class="ep-side-title">Queue · {filter_status}</div>',
            unsafe_allow_html=True,
        )

        if not filtered:
            st.caption(f"No {filter_status.lower()} documents.")
        else:
            query = st.text_input(
                "Search",
                placeholder="Search document ID…",
                label_visibility="collapsed",
                key="queue_search",
            )

            STATUS_ICON = {
                "approved": "✓", "flagged": "⚑", "rejected": "✕", "pending": "○",
            }
            sel = st.session_state.selected_idx
            for i, (d, status) in enumerate(filtered):
                d_id = d.get("document_id", d.get("id", "?"))
                if query and query.lower() not in d_id.lower():
                    continue
                if st.button(
                    f"{STATUS_ICON.get(status, '○')}  {d_id}",
                    key=f"q_{i}",
                    use_container_width=True,
                    type="primary" if i == sel else "secondary",
                ):
                    st.session_state.selected_idx = i
                    st.rerun()

            st.divider()

            pg_l, pg_r = st.columns(2)
            with pg_l:
                if st.button("← Prev", use_container_width=True, disabled=(sel == 0), key="pg_prev"):
                    st.session_state.selected_idx = sel - 1
                    st.rerun()
            with pg_r:
                if st.button("Next →", use_container_width=True, disabled=(sel >= len(filtered) - 1), key="pg_next"):
                    st.session_state.selected_idx = sel + 1
                    st.rerun()

            st.caption(f"Document {sel + 1} of {len(filtered)}")

        st.divider()
        if st.button("Sign out", use_container_width=True, key="signout"):
            st.session_state.authenticated = False
            st.rerun()

    if not filtered:
        st.info(f"No documents in the “{filter_status}” view.")
        return

    # ── Selected Document ─────────────────────────────────────────────────
    doc, doc_status = filtered[st.session_state.selected_idx]
    doc_id: str = doc.get("document_id", doc.get("id", "unknown"))

    # Fetch IIIF metadata for pre-fill (non-blocking: runs after doc is selected)
    manifest_meta = get_manifest_metadata(doc_id)
    iiif_title = manifest_meta.get("title", "")

    # ── Document header ────────────────────────────────────────────────────
    pill_class = f"ep-pill-{doc_status}"
    pill_label = doc_status.upper()

    # Reviewer-curated challenge tags (seed from the pipeline's known_challenges).
    tags_key = f"tags_{doc_id}"
    if tags_key not in st.session_state:
        st.session_state[tags_key] = list(doc.get("known_challenges", []))
    current_tags = st.session_state[tags_key]

    tags_html = (
        "".join(f'<span class="ep-tag">{c}</span>' for c in current_tags)
        or '<span class="ep-tag ep-tag-empty">no tags</span>'
    )

    header_right = f'<span class="ep-pill {pill_class}">{pill_label}</span>'
    doc_title_line = (
        f'<div class="ep-doc-title">{iiif_title}</div>' if iiif_title else ""
    )

    st.markdown(
        f"""
        <div class="ep-doc-header">
          <div style="display:flex; justify-content:space-between; align-items:flex-start;">
            <div>
              <div class="ep-doc-id">{doc_id}</div>
              {doc_title_line}
              <div style="margin-top:6px;">{tags_html}</div>
            </div>
            <div style="margin-top:2px;">{header_right}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Document info band (provenance, not accuracy) ──────────────────────
    page_count = doc.get("page_count", "—")
    doc_type = doc.get("doc_type", "—")
    model_name = doc.get("model") or doc.get("method") or "—"
    doc_date = manifest_meta.get("date", doc.get("metadata", {}).get("date", "—")) or "—"

    def _divider() -> str:
        return '<div style="width:1px;background:#d2d2d7;height:32px;"></div>'

    info_cells = [
        ("Type", doc_type, "#1d1d1f"),
        ("Pages", page_count, "#1d1d1f"),
        ("Model", model_name, "#6e6e73"),
        ("Date", doc_date, "#6e6e73"),
    ]
    cells_html = _divider().join(
        f'<div class="ep-quality-item">'
        f'<span class="ep-quality-num" style="color:{color};font-size:16px;">{value}</span>'
        f'<span class="ep-quality-lbl">{label}</span>'
        f"</div>"
        for label, value, color in info_cells
    )
    st.markdown(
        f'<div class="ep-quality-band">{cells_html}</div>',
        unsafe_allow_html=True,
    )

    # ── Unified viewer: source + transcription in one embedding ────────────
    image_urls = get_image_urls(doc_id)
    prediction = doc.get("prediction", "[No transcription available]")

    reset_version = st.session_state.get(f"reset_{doc_id}", 0)
    edited, notes = render_unified_viewer(
        doc_id, image_urls, prediction, height=720, version=reset_version
    )

    st.markdown(
        f'<div style="text-align:right;margin-top:6px;">'
        f'<a href="{IIIF_DOC_BASE}/{doc_id}" target="_blank" '
        f'style="font-size:12px;color:#0066cc;text-decoration:none;font-weight:500;">'
        f"Open in archive ↗</a></div>",
        unsafe_allow_html=True,
    )

    # ── Dataset tags (challenge labels for future training) ────────────────
    with st.expander("Dataset Tags · document challenges", expanded=True):
        st.markdown(
            '<div style="font-size:12px;color:#6e6e73;margin-bottom:8px;">'
            "Curate the challenge labels for this document. These are saved with "
            "every review action and exported in the JSON to build the training dataset."
            "</div>",
            unsafe_allow_html=True,
        )

        sel_key = f"tagsel_{doc_id}"
        custom_key = f"tagcustom_{doc_id}"
        seed = doc.get("known_challenges", [])
        if sel_key not in st.session_state:
            st.session_state[sel_key] = [t for t in seed if t in CHALLENGE_TAGS]
        if custom_key not in st.session_state:
            st.session_state[custom_key] = ", ".join(
                t for t in seed if t not in CHALLENGE_TAGS
            )

        sel = st.multiselect(
            "Challenge tags",
            options=CHALLENGE_TAGS,
            format_func=lambda t: t.replace("_", " "),
            key=sel_key,
            help="Standard vocabulary: "
            + " · ".join(f"{k} — {v}" for k, v in CHALLENGE_TAG_HELP.items()),
        )
        custom_val = st.text_input(
            "Custom tags (comma-separated)",
            placeholder="e.g. telegram, letterpress, technical_terms",
            key=custom_key,
        )
        custom_tags = [
            c.strip().lower().replace(" ", "_")
            for c in custom_val.split(",")
            if c.strip()
        ]
        st.session_state[tags_key] = sel + [c for c in custom_tags if c not in sel]

    current_tags = st.session_state[tags_key]

    # ── Actions ───────────────────────────────────────────────────────────
    st.markdown("<div style='margin-top:4px;'></div>", unsafe_allow_html=True)

    def _next_pending_idx(current: int) -> int | None:
        """Return the index of the next unreviewed document after current."""
        for i in range(current + 1, len(filtered)):
            d, _ = filtered[i]
            d_id = d.get("document_id", d.get("id"))
            if reviewed.get(d_id, "pending") == "pending":
                return i
        return None

    _meta_sug = st.session_state.get(f"meta_sug_{doc_id}", {})

    act1, act2, act3, act4, act5 = st.columns([2.2, 1.8, 1.8, 1.8, 2.3])

    with act1:
        if st.button(
            "Approve",
            type="primary",
            icon=":material/check_circle:",
            use_container_width=True,
            key="btn_approve",
        ):
            save_review(doc, edited, "approved", notes, _meta_sug, current_tags)
            st.toast(f"{doc_id} approved", icon="✅")
            nxt = _next_pending_idx(st.session_state.selected_idx)
            if nxt is not None:
                st.session_state.selected_idx = nxt
            st.rerun()

    with act2:
        if st.button(
            "Flag",
            icon=":material/flag:",
            use_container_width=True,
            key="btn_flag",
        ):
            save_review(doc, edited, "flagged", notes, _meta_sug, current_tags)
            st.toast(f"{doc_id} flagged", icon="🚩")
            st.rerun()

    with act3:
        if st.button(
            "Reject",
            icon=":material/cancel:",
            use_container_width=True,
            key="btn_reject",
        ):
            save_review(doc, edited, "rejected", notes, _meta_sug, current_tags)
            st.toast(f"{doc_id} rejected", icon="❌")
            st.rerun()

    with act4:
        if st.button(
            "Reset",
            icon=":material/restart_alt:",
            use_container_width=True,
            key="btn_reset",
            help="Discard edits and restore the original transcription",
        ):
            st.session_state[f"reset_{doc_id}"] = reset_version + 1
            st.toast(f"{doc_id} reset to original", icon="🔄")
            st.rerun()

    with act5:
        export_record = build_review_record(
            doc, edited, doc_status, notes, _meta_sug, current_tags
        )
        export_bytes = json.dumps(
            export_record, indent=2, ensure_ascii=False
        ).encode("utf-8")
        st.download_button(
            "Export JSON",
            data=export_bytes,
            file_name=f"{doc_id}.json",
            mime="application/json",
            icon=":material/download:",
            use_container_width=True,
            key="btn_export",
        )

    # ── Metadata Suggestions (Stage 5) ────────────────────────────────────
    doc_meta = doc.get("metadata", {})

    with st.expander("Metadata Suggestions", expanded=False):
        st.markdown(
            '<div style="font-size:12px;color:#6e6e73;margin-bottom:10px;">'
            "Pre-filled from the Edison Digital archive and AI pipeline. "
            "Edit and save with any review action."
            "</div>",
            unsafe_allow_html=True,
        )
        mc1, mc2 = st.columns(2)

        with mc1:
            names_val = st.text_input(
                "Names mentioned",
                value=", ".join(doc.get("metadata_suggestions", {}).get("names", [])),
                placeholder="e.g. Kennelly, Arthur Edwin",
                key=f"meta_names_{doc_id}",
            )
            places_val = st.text_input(
                "Places",
                value=", ".join(doc.get("metadata_suggestions", {}).get("places", [])),
                placeholder="e.g. Orange, N.J.; New York",
                key=f"meta_places_{doc_id}",
            )
            dates_val = st.text_input(
                "Dates",
                value=manifest_meta.get("date", doc_meta.get("date", "")),
                key=f"meta_dates_{doc_id}",
            )

        with mc2:
            orgs_val = st.text_input(
                "Organizations",
                value=", ".join(doc.get("metadata_suggestions", {}).get("organizations", [])),
                placeholder="e.g. Edison Machine Works",
                key=f"meta_orgs_{doc_id}",
            )
            topics_val = st.text_input(
                "Topics / inventions",
                value=", ".join(
                    [str(s) for s in doc.get("metadata_suggestions", {}).get("topics", [])]
                    or manifest_meta.get("subject", [])
                ),
                placeholder="e.g. Phonograph; Electric lamp",
                key=f"meta_topics_{doc_id}",
            )
            author_val = st.text_input(
                "Author",
                value=manifest_meta.get(
                    "author", doc_meta.get("author", doc.get("metadata", {}).get("author", ""))
                ),
                key=f"meta_author_{doc_id}",
            )

        st.session_state[f"meta_sug_{doc_id}"] = {
            "names": [n.strip() for n in names_val.split(",") if n.strip()],
            "places": [p.strip() for p in places_val.split(",") if p.strip()],
            "dates": [d.strip() for d in dates_val.split(",") if d.strip()],
            "organizations": [o.strip() for o in orgs_val.split(",") if o.strip()],
            "topics": [t.strip() for t in topics_val.split(",") if t.strip()],
            "author": author_val,
        }

        # Editor's notes from manifest (read-only reference)
        editors_notes = manifest_meta.get("editors_notes", "")
        if editors_notes:
            st.markdown(
                '<div class="ep-section" style="margin-top:10px;">Editor\'s Notes (archive)</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div style="font-size:13px;color:#3a3a3c;background:#f5f5f7;'
                f'border-radius:8px;padding:10px 12px;border:1px solid #d2d2d7;">'
                f"{editors_notes}</div>",
                unsafe_allow_html=True,
            )

    # ── Pipeline Details (preserved hook) ─────────────────────────────────
    with st.expander("Pipeline Details", expanded=False):
        method = doc.get("method", "—")
        model = doc.get("model", "—")
        prompt_ver = doc.get("prompt_version", "—")
        run_date = doc.get("run_date", "—")

        st.markdown(
            f"""
            <div class="ep-pipeline-row">
              <div class="ep-pipeline-item">
                <span class="ep-pipeline-key">Method</span>
                <span class="ep-pipeline-val">{method}</span>
              </div>
              <div class="ep-pipeline-item">
                <span class="ep-pipeline-key">Model</span>
                <span class="ep-pipeline-val">{model}</span>
              </div>
              <div class="ep-pipeline-item">
                <span class="ep-pipeline-key">Prompt version</span>
                <span class="ep-pipeline-val">{prompt_ver}</span>
              </div>
              <div class="ep-pipeline-item">
                <span class="ep-pipeline-key">Run date</span>
                <span class="ep-pipeline-val">{run_date[:10] if run_date and run_date != "—" else "—"}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        usage = doc.get("usage", {})
        if isinstance(usage, dict) and usage:
            st.markdown("<div style='margin-top:12px;'></div>", unsafe_allow_html=True)
            u1, u2, u3 = st.columns(3)
            u1.metric("Prompt tokens", f"{usage.get('prompt_tokens', 0):,}")
            u2.metric("Completion tokens", f"{usage.get('completion_tokens', 0):,}")
            u3.metric("Cost", f"${usage.get('cost', 0):.4f}")

        # Future pipeline output hooks — rendered when present, silent otherwise
        raw_keys = {
            "raw_ocr": "Raw OCR",
            "raw_htr": "Raw HTR",
            "raw_vlm": "Raw VLM",
            "hybrid": "Hybrid",
        }
        present_raws = {k: v for k, v in raw_keys.items() if doc.get(k)}
        if present_raws:
            st.markdown(
                '<div class="ep-section" style="margin-top:14px;">Pipeline Outputs</div>',
                unsafe_allow_html=True,
            )
            for key, label in present_raws.items():
                with st.expander(label, expanded=False):
                    st.text(doc[key])

        page_map = doc.get("page_to_text_mapping")
        if page_map:
            st.markdown(
                '<div class="ep-section" style="margin-top:14px;">Page-to-text mapping</div>',
                unsafe_allow_html=True,
            )
            st.json(page_map)

    # ── Document Metadata ─────────────────────────────────────────────────
    with st.expander("Document Metadata", expanded=False):
        dm1, dm2, dm3 = st.columns(3)

        dm1.markdown(f"**Type:** {doc.get('doc_type', '—')}")
        dm1.markdown(f"**Book type:** {doc.get('book_type', '—')}")
        dm1.markdown(f"**Pages:** {doc.get('page_count', '—')}")

        dm2.markdown(
            f"**Author:** {manifest_meta.get('author', doc_meta.get('author', '—'))}"
        )
        dm2.markdown(
            f"**Recipient:** {manifest_meta.get('recipient', doc_meta.get('recipient', '—'))}"
        )
        dm2.markdown(f"**Date:** {manifest_meta.get('date', doc_meta.get('date', '—'))}")

        microfilm = manifest_meta.get("microfilm_id", doc_meta.get("microfilm_id", "—"))
        dm3.markdown(f"**Microfilm:** {microfilm}")
        dm3.markdown(f"**Doc ID:** {doc_meta.get('doc_id', doc_id)}")

        subjects = manifest_meta.get("subject") or doc_meta.get("subject", [])
        if subjects:
            st.markdown(f"**Subjects:** {', '.join(str(s) for s in subjects)}")

    # ── Footer ─────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="ep-footer">'
        "<span>Edison Papers · Transcription Workbench</span>"
        '<span>Source imagery via '
        '<a href="https://edisondigital.rutgers.edu" target="_blank">Edison Digital (IIIF)</a>'
        "</span>"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
