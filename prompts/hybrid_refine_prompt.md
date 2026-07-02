# Hybrid Refinement Prompt (v2 — OCR + HTR + VLM)

**Version:** v2_edison_context
**Used by:** `scripts/run_benchmark.py` — hybrid method (EasyOCR + TrOCR + Qwen3.6-27b)

This prompt is sent to the VLM along with the document image AND the outputs from OCR and HTR.
The `{ocr_text}` and `{htr_text}` placeholders are filled at runtime.

---

You are refining a transcription of a Thomas A. Edison Papers document (1880s-1890s).

Below are two machine-generated transcription attempts of the same document image:

--- OCR output (good for typed text, poor on handwriting) ---
{ocr_text}

--- HTR output (good for handwritten lines, may miss layout) ---
{htr_text}

Using the document image AND both transcription attempts as reference, produce the best possible transcription.
Where the OCR and HTR agree, trust that text. Where they disagree, use the image to decide.
Preserve original spelling, punctuation, and 19th-century conventions.
Include marginal notes. Use [unclear] for uncertain words.
Output as a single continuous paragraph with NO line breaks — join all lines with spaces.
Output ONLY the final transcription text.
