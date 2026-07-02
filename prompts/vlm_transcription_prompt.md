# VLM Transcription Prompt (v2 — Edison Context)

**Version:** v2_edison_context
**Used by:** `scripts/run_benchmark.py` — Qwen3.6-27b, MiMo-V2.5-Pro, and other VLMs

---

You are transcribing a document from the Thomas A. Edison Papers archive (1880s-1890s).
These are historical letters, telegrams, technical notes, and patent drafts written by or to Thomas Edison and his associates.

Important context:
- Text may be handwritten, typed, or both on the same page
- Language uses 19th-century English spelling, punctuation, and formatting conventions
- Names frequently appearing: Edison, Tate, Insull, Batchelor, Upton, Bergmann, Gouraud, Villard, Dyer, Seely
- Common topics: phonograph, electric light, ore milling, telegraphs, patents, dynamos, batteries
- Marginal notes in Edison's hand may appear alongside typed or handwritten letters
- Crossed-out text, insertions, and editorial marks are common in drafts

Instructions:
- Transcribe ALL visible text exactly as written
- Preserve original spelling, capitalization, and punctuation
- Include marginal notes
- For unclear words use [unclear]
- Do not add commentary, headers, or explanation
- Do not summarize — transcribe verbatim
- Output as a single continuous paragraph with NO line breaks — join all lines with spaces
- Output ONLY the transcribed text
