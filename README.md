# Edison Papers — AI-Assisted Transcription Benchmark

A benchmark-first pipeline for AI-assisted transcription of historical documents from the
[Thomas A. Edison Papers](https://edisondigital.rutgers.edu) archive (1880s–1890s letters,
telegrams, technical notes, and patent drafts).

The project evaluates OCR, HTR, VLM, and hybrid transcription methods against a small,
reliably proofread ground-truth set, then feeds the best method into a **human-in-the-loop
review workbench** that produces clean, reviewed transcriptions as structured JSON for
future database integration and model training.

> **Scope:** This is a *pilot*, not a full-archive system. The goal is to understand which
> methods work for which document types, how much human correction is needed, and what output
> format is useful — before scaling.

---

## Highlights

- **8 methods** benchmarked: 2 local OCR, 4 cloud VLMs, 2 hybrid pipelines.
- **26 evaluated documents** from Volume 9 (2 outliers excluded), labeled with challenge tags.
- **Best method:** `hybrid-paddle-qwen` — **CER 0.199 / WER 0.270**.
- Evaluation broken down **by document challenge** (handwriting, typed, faded, crossout, etc.).
- A polished **Streamlit review app** (`app/`) for human correction, tagging, and JSON export.

---

## Results

### Overall accuracy by method

![Overall CER and WER by method](results/plots/overall_comparison.png)

| Method | Type | Docs | Avg CER | Avg WER | Total Cost | Prompt Tok | Completion Tok |
|--------|------|-----:|--------:|--------:|-----------:|-----------:|---------------:|
| **hybrid-paddle-qwen** | Hybrid | 19 | **0.1992** | **0.2698** | $0.1801 | 29,329 | 62,516 |
| hybrid-doctr-qwen | Hybrid | 20 | 0.2189 | 0.2791 | $0.2019 | 32,454 | 70,806 |
| qwen3.6-27b | VLM | 25 | 0.2254 | 0.2850 | $0.5692 | 46,052 | 202,890 |
| qwen3.6-flash | VLM | 25 | 0.2359 | 0.3002 | $0.1747 | 46,604 | 147,486 |
| llama-4-scout | VLM | 25 | 0.2391 | 0.3311 | $0.0134 | 82,781 | 9,106 |
| paddleocr-vl | OCR-VL | 26 | 0.2440 | 0.3196 | local | – | – |
| mistral-small-3.2 | VLM | 26 | 0.4516 | 0.5031 | $0.0089 | 61,389 | 13,789 |
| doctr | OCR | 26 | 0.5162 | 0.8233 | local | – | – |

*Lower is better. Outlier documents (`fp0512`, `PM890910B-1`) are excluded from all averages.*

### Accuracy by document challenge

![CER by challenge type](results/plots/cer_by_challenge.png)

![CER heatmap: method vs challenge](results/plots/cer_heatmap.png)

| Challenge | doctr | qwen3.6-27b | qwen3.6-flash | llama-4-scout | mistral-small-3.2 | paddleocr-vl | hybrid-doctr-qwen | hybrid-paddle-qwen |
|-----------|------:|------------:|--------------:|--------------:|------------------:|-------------:|------------------:|-------------------:|
| handwriting   | 0.526 | 0.249 | 0.270 | 0.258 | 0.248 | 0.269 | 0.249 | **0.216** |
| typed         | 0.431 | 0.195 | 0.207 | 0.206 | 0.516 | 0.210 | 0.171 | **0.133** |
| marginal_note | 0.490 | 0.238 | 0.251 | 0.206 | 0.256 | 0.237 | 0.237 | **0.184** |
| faded         | 0.371 | 0.113 | 0.120 | 0.190 | 0.132 | 0.190 | **0.110** | 0.140 |
| crossout      | 0.688 | 0.321 | 0.340 | 0.332 | 0.362 | 0.300 | 0.322 | **0.272** |
| insertion     | 0.543 | 0.269 | 0.295 | 0.225 | **0.217** | 0.279 | 0.244 | 0.220 |
| long_document | 0.609 | 0.068 | 0.082 | 0.151 | 1.079 | 0.114 | 0.066 | **0.055** |

*Values are average CER; `n` per cell varies. Best per row in **bold**.*

### Per-document distribution & method strengths

![Per-document CER distribution](results/plots/per_doc_cer_scatter.png)

![Method strengths radar](results/plots/method_radar.png)

### Key findings

1. **Best overall:** `hybrid-paddle-qwen` (CER 0.199) — PaddleOCR-VL layout + Qwen refinement.
2. **Best for typed text:** `hybrid-paddle-qwen` (CER 0.133).
3. **Best for handwriting:** `hybrid-paddle-qwen` (CER 0.216).
4. **Best for faded documents:** `hybrid-doctr-qwen` (CER 0.110).
5. **docTR (local OCR)** is fast but struggles badly with handwriting and layout (CER 0.516).
6. **Hybrid ≠ guaranteed win:** hybrid pipelines help most on typed/long documents; on some
   challenges a standalone VLM is competitive.

See [`results/error_analysis/error_analysis.md`](results/error_analysis/error_analysis.md) for
per-document failure/success breakdowns and the outlier root-cause analysis.

---

## Pipeline

```
document image + IIIF metadata
        ↓
OCR / HTR / VLM / Hybrid draft transcription
        ↓
structured JSON output (text + challenge tags + provenance)
        ↓
human review & correction  ← Streamlit workbench (app/)
        ↓
clean reviewed transcription (JSON)  →  future DB integration
```

**Methods benchmarked**

| Group | Method | Notes |
|-------|--------|-------|
| OCR | docTR | Local, fast, weak on handwriting |
| OCR-VL | PaddleOCR-VL 1.6 | Local, strong layout handling |
| VLM | Qwen3.6-27B / Flash | Via OpenRouter |
| VLM | Llama-4-Scout | Via OpenRouter, very cheap |
| VLM | Mistral-Small-3.2 | Via OpenRouter |
| Hybrid | docTR + Qwen, PaddleOCR + Qwen | OCR draft → VLM refinement |

---

## Repository structure

```
edison-dataset/
├── app/                    # Streamlit human-review workbench (Stage 5)
│   ├── review_app.py       # Main app (login, viewer, tag editor, JSON export)
│   ├── frontend/           # Custom OpenSeadragon + editor component
│   ├── inbox/              # Documents awaiting review (pipeline output)
│   └── reviewed/           # Human-approved output JSON
├── data/
│   ├── raw/volume_09/      # Source images + IIIF manifests
│   └── benchmark/benchmark_v0/ground_truth/   # Proofread ground truth
├── outputs/                # Raw model outputs (ocr/ vlm/ hybrid/)
├── prompts/                # VLM transcription + hybrid refine prompts
├── results/
│   ├── tables/             # benchmark_results.csv, evaluation_summary.{md,json}
│   ├── plots/              # Generated comparison plots
│   └── error_analysis/     # error_analysis.md
└── scripts/
    ├── run_benchmark.py    # Run OCR/VLM/hybrid over the benchmark
    ├── evaluate.py         # Compute CER/WER + summaries
    ├── generate_plots.py   # Produce the plots shown above
    └── build_automated_dataset.py
```

---

## Getting started

### 1. Install dependencies

```bash
pip install streamlit matplotlib numpy pillow jiwer
# plus method-specific packages (docTR, PaddleOCR, etc.) as needed
```

### 2. Configure your API key

Cloud VLMs are called through [OpenRouter](https://openrouter.ai). Put your key in a local
`.env` file (git-ignored — **never commit secrets**):

```
OPENROUTER_KEY=sk-or-v1-...
```

The scripts read `OPENROUTER_KEY` from the environment, falling back to `.env`.

### 3. Run the benchmark

```bash
# All methods over the full benchmark
python scripts/run_benchmark.py

# Subset of methods, limited docs
python scripts/run_benchmark.py --methods doctr,qwen3.6-27b --limit 5
```

### 4. Evaluate & plot

```bash
python scripts/evaluate.py          # -> results/tables/
python scripts/generate_plots.py    # -> results/plots/
```

### 5. Launch the review workbench

```bash
cd app
python -m streamlit run review_app.py
```

Then open http://localhost:8501 and sign in.

---

## Human review workbench

The `app/` Streamlit app is the Stage 5 deliverable — a production-style tool for reviewing
*new* documents (no ground truth) that the pipeline has transcribed:

- **Unified viewer** — deep-zoom source image (IIIF/OpenSeadragon) beside editable transcription.
- **Challenge tagging** — reviewers curate dataset labels (`handwriting`, `typed`, `faded`,
  `crossout`, `insertion`, `marginal_note`, `table`, `long_document`, plus custom tags).
- **Review actions** — Approve / Flag / Reject / Reset, with a queue and status navigation.
- **JSON export** — reviewed text, curated tags, and pipeline provenance in a training-ready schema.

---

## Notes

- **Transcription target:** readable, searchable text linked to the original image — *not* a
  full diplomatic/TEI scholarly edition.
- **Ground truth** comes only from proofread book-edition transcriptions; AI output and rough
  notes are never treated as ground truth.
- Outliers `fp0512` / `PM890910B-1` contain French newspaper text around a short English note;
  VLMs transcribe everything visible while ground truth covers only the English portion, so they
  are excluded from aggregates.
