"""
Stage 2 Benchmark v2: OCR / HTR / VLM / Hybrid transcription evaluation.

Methods:
  OCR:    EasyOCR (local)
  HTR:    TrOCR-large-handwritten (local, HuggingFace)
  VLM:    Qwen3.6-27b, Xiaomi MiMo-V2.5-Pro (OpenRouter)
  Hybrid: EasyOCR + TrOCR + VLM refinement

Evaluates CER, WER against ground truth. Logs per-document outputs + summary.

Usage:
  python scripts/run_benchmark.py
  python scripts/run_benchmark.py --methods doctr,qwen3.6-27b --limit 5
"""

import base64
import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError

from PIL import Image
from jiwer import cer, wer

BASE = Path(__file__).resolve().parent.parent
GT_DIR = BASE / 'data' / 'benchmark' / 'benchmark_v0' / 'ground_truth'
IMG_DIR = BASE / 'data' / 'raw' / 'volume_09' / 'images'
OUTPUTS_DIR = BASE / 'outputs'
RESULTS_DIR = BASE / 'results'

def _load_env_key(name: str) -> str:
    """Read a secret from the environment, falling back to a local .env file.

    Keeps API keys out of source control — never hardcode secrets here.
    """
    val = os.getenv(name)
    if val:
        return val.strip()
    env_path = BASE / '.env'
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, _, value = line.partition('=')
            if key.strip() == name:
                return value.strip().strip('"').strip("'")
    return ''


OPENROUTER_KEY = _load_env_key('OPENROUTER_KEY')
OPENROUTER_URL = 'https://openrouter.ai/api/v1/chat/completions'

VLM_PROMPT = """You are transcribing a document from the Thomas A. Edison Papers archive (1880s-1890s).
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
- Output ONLY the transcribed text"""

METHODS = {
    'doctr': {'type': 'ocr', 'model': 'docTR (FAST + CRNN VGG16)', 'local': True},
    'paddleocr-vl': {'type': 'ocr', 'model': 'PaddleOCR-VL-1.6 (0.9B)', 'local': True},
    'qwen3.6-27b': {'type': 'vlm', 'model': 'qwen/qwen3.6-27b', 'local': False},
    'qwen3.6-flash': {'type': 'vlm', 'model': 'qwen/qwen3.6-flash', 'local': False},
    'llama-4-scout': {'type': 'vlm', 'model': 'meta-llama/llama-4-scout', 'local': False},
    'mistral-small-3.2': {'type': 'vlm', 'model': 'mistralai/mistral-small-3.2-24b-instruct', 'local': False},
    'hybrid-doctr-qwen': {'type': 'hybrid', 'model': 'docTR + Qwen3.6-27b', 'local': False},
    'hybrid-paddle-qwen': {'type': 'hybrid', 'model': 'PaddleOCR-VL + Qwen3.6-27b', 'local': False},
}

HYBRID_REFINE_PROMPT = """Below is an OCR-generated transcription of a Thomas A. Edison Papers document (1880s-1890s). It may contain errors. Correct it using the document image.

OCR text:
{ocr_text}

RULES:
- Output ONLY the corrected transcription text — no analysis, no explanations, no headers, no reasoning
- Do NOT describe what you see or explain your process
- Do NOT add any text that is not visible in the document
- Preserve original spelling, punctuation, and 19th-century conventions
- Output as a single continuous paragraph with NO line breaks
- Start immediately with the document text"""


# ── OCR: PaddleOCR-VL ──────────────────────────────────────────────────────────

_paddlevl_model = None

def run_paddleocr_vl(img_path):
    global _paddlevl_model
    if _paddlevl_model is None:
        import warnings
        warnings.filterwarnings('ignore')
        from paddleocr import PaddleOCRVL
        _paddlevl_model = PaddleOCRVL()

    result = _paddlevl_model.predict(str(img_path))
    for res in result:
        md = res.markdown
        if isinstance(md, dict) and 'markdown_texts' in md:
            text = md['markdown_texts']
        elif isinstance(md, str):
            text = md
        else:
            text = str(md)
        # Strip embedded HTML (img/div blocks for figures, tables) and markdown formatting
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'#+ ', '', text)
        text = re.sub(r'\*+', '', text)
        text = re.sub(r'\s*\n\s*', ' ', text)
        text = re.sub(r'  +', ' ', text)
        return text.strip()
    return ''


# ── OCR: docTR ─────────────────────────────────────────────────────────────────

_doctr_model = None

def run_doctr(img_path):
    global _doctr_model
    if _doctr_model is None:
        from doctr.models import ocr_predictor
        _doctr_model = ocr_predictor(pretrained=True)

    from doctr.io import DocumentFile
    doc = DocumentFile.from_images(str(img_path))
    result = _doctr_model(doc)

    text_parts = []
    for page in result.pages:
        for block in page.blocks:
            for line in block.lines:
                line_text = ' '.join(w.value for w in line.words)
                text_parts.append(line_text)
    return ' '.join(text_parts)


# ── VLM via OpenRouter ─────────────────────────────────────────────────────────

def run_vlm(img_path, model_id, prompt=VLM_PROMPT, retries=5):
    img_b64 = base64.b64encode(img_path.read_bytes()).decode('ascii')
    payload = json.dumps({
        'model': model_id,
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'text', 'text': prompt},
                {'type': 'image_url', 'image_url': {
                    'url': f'data:image/jpeg;base64,{img_b64}'
                }},
            ],
        }],
        'temperature': 0,
        'max_tokens': 4096,
        'include_reasoning': False,
        # Qwen3.6 is a hybrid-reasoning model. Left alone it can spend the entire max_tokens budget
        # on internal reasoning and return content=None with finish_reason="length" -- which is what
        # dropped 6-7 documents from each hybrid method. include_reasoning only hides reasoning from
        # the response; this switches the generation off. Raising max_tokens does not help (12k
        # tokens, still empty), and this path is ~27x cheaper on the pages that were failing.
        'reasoning': {'enabled': False},
        'provider': {'ignore': ['Phala']},
    }).encode('utf-8')

    for attempt in range(retries):
        try:
            req = Request(OPENROUTER_URL, data=payload, headers={
                'Authorization': f'Bearer {OPENROUTER_KEY}',
                'Content-Type': 'application/json',
                'HTTP-Referer': 'https://edison-dataset-benchmark',
            })
            with urlopen(req, timeout=45) as resp:
                result = json.loads(resp.read())
            choice = (result.get('choices') or [{}])[0]
            content = (choice.get('message') or {}).get('content')
            if content is None:
                # Say *why* it was empty. Collapsing an API error, a truncation and a genuine null
                # into one message is what made this take a day to diagnose.
                detail = result.get('error') or f'finish_reason={choice.get("finish_reason")!r}'
                if attempt < retries - 1:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise ValueError(f'Empty response after {retries} attempts: {detail}')
            usage = result.get('usage', {})
            content = re.sub(r'\s*\n\s*', ' ', content).strip()
            return content, usage
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(3)
                continue
            raise


# ── Hybrid: OCR + HTR + VLM refinement ────────────────────────────────────────

def run_hybrid(img_path, ocr_method='doctr'):
    if ocr_method == 'paddleocr-vl':
        ocr_text = run_paddleocr_vl(img_path)
    else:
        ocr_text = run_doctr(img_path)
    prompt = HYBRID_REFINE_PROMPT.format(ocr_text=ocr_text, htr_text='[not available]')
    refined, usage = run_vlm(img_path, 'qwen/qwen3.6-27b', prompt=prompt)
    return refined, usage, ocr_text, None


# ── Evaluation ─────────────────────────────────────────────────────────────────

def normalize(text):
    # Normalize dashes to ASCII hyphen
    text = text.replace('—', '-').replace('–', '-').replace('‒', '-').replace('‐', '-')
    # Remove bracketed editorial annotations
    text = re.sub(r'\[.*?\]', '', text)
    return re.sub(r'\s+', ' ', text.strip().lower())


def evaluate(prediction, reference):
    pred, ref = normalize(prediction), normalize(reference)
    if not ref:
        return {'cer': None, 'wer': None}
    return {'cer': round(cer(ref, pred), 4), 'wer': round(wer(ref, pred), 4)}


# ── Runner ─────────────────────────────────────────────────────────────────────

def _get_pages(entry):
    """Return list of (page_id, image_path) for a ground truth entry."""
    if 'pages' in entry:
        return [(p['page_id'], IMG_DIR / f'{p["page_id"]}.jpg') for p in entry['pages']]
    return [(entry['id'], IMG_DIR / f'{entry["id"]}.jpg')]


def _run_on_page(method_name, method_info, img_path):
    """Run a single method on one page image. Returns (prediction, usage)."""
    if method_name == 'paddleocr-vl':
        return run_paddleocr_vl(img_path), {}
    elif method_name == 'doctr':
        return run_doctr(img_path), {}
    elif method_name == 'hybrid-doctr-qwen':
        pred, usage, _, _ = run_hybrid(img_path, ocr_method='doctr')
        time.sleep(1.5)
        return pred, usage
    elif method_name == 'hybrid-paddle-qwen':
        pred, usage, _, _ = run_hybrid(img_path, ocr_method='paddleocr-vl')
        time.sleep(1.5)
        return pred, usage
    else:
        pred, usage = run_vlm(img_path, method_info['model'])
        time.sleep(1.5)
        return pred, usage


def run_method(method_name, method_info, gt_files, limit=None):
    mtype = method_info['type']
    out_dir = OUTPUTS_DIR / mtype / method_name
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    files = gt_files[:limit] if limit else gt_files

    for i, gt_path in enumerate(files):
        entry = json.loads(gt_path.read_text(encoding='utf-8'))
        doc_id = entry['id']
        pages = _get_pages(entry)

        # Skip if all page images missing
        existing = [(pid, p) for pid, p in pages if p.exists()]
        if not existing:
            continue

        # Skip entirely if a valid doc-level result already exists
        doc_cache = out_dir / f'{doc_id}.json'
        if doc_cache.exists():
            cached_doc = json.loads(doc_cache.read_text(encoding='utf-8'))
            if cached_doc.get('metrics', {}).get('cer') is not None:
                print(f'  [{i+1}/{len(files)}] {doc_id} -> cached (CER={cached_doc["metrics"]["cer"]:.3f})')
                results.append(cached_doc)
                continue

        print(f'  [{i+1}/{len(files)}] {doc_id} ({len(existing)} pg)', end=' ', flush=True)
        start = time.time()

        try:
            page_preds = []
            total_cost = 0.0
            total_prompt_tokens = 0
            total_completion_tokens = 0

            # Check for existing per-page outputs (resume support)
            for page_id, img_path in existing:
                cached = out_dir / f'{page_id}.json'
                if cached.exists():
                    cached_data = json.loads(cached.read_text(encoding='utf-8'))
                    page_preds.append(cached_data.get('prediction', ''))
                    pu = cached_data.get('usage', {})
                    if isinstance(pu, dict):
                        total_cost += pu.get('cost', 0) or 0
                        total_prompt_tokens += pu.get('prompt_tokens', 0) or 0
                        total_completion_tokens += pu.get('completion_tokens', 0) or 0
                else:
                    pred, usage = _run_on_page(method_name, method_info, img_path)
                    page_preds.append(pred)
                    if isinstance(usage, dict):
                        total_cost += usage.get('cost', 0) or 0
                        total_prompt_tokens += usage.get('prompt_tokens', 0) or 0
                        total_completion_tokens += usage.get('completion_tokens', 0) or 0
                    # Save per-page output
                    page_out = {
                        'page_id': page_id, 'method': method_name,
                        'prediction': pred, 'usage': usage,
                        'run_date': datetime.now().isoformat(),
                    }
                    cached.write_text(json.dumps(page_out, indent=2, ensure_ascii=False), encoding='utf-8')

            # Merge all page predictions into one document prediction
            merged_pred = ' '.join(page_preds)
            elapsed = round(time.time() - start, 2)
            metrics = evaluate(merged_pred, entry.get('transcription', ''))

            print(f'CER={metrics["cer"]:.3f} WER={metrics["wer"]:.3f} ({elapsed}s)')

            output = {
                'document_id': doc_id,
                'method': method_name,
                'model': method_info['model'],
                'doc_type': entry.get('doc_type', ''),
                'book_type': entry.get('book_type', ''),
                'known_challenges': entry.get('known_challenges', []),
                'page_count': len(existing),
                'prediction': merged_pred,
                'ground_truth': entry.get('transcription', ''),
                'metrics': metrics,
                'usage': {
                    'cost': round(total_cost, 6),
                    'prompt_tokens': total_prompt_tokens,
                    'completion_tokens': total_completion_tokens,
                },
                'runtime_seconds': elapsed,
                'run_date': datetime.now().isoformat(),
                'prompt_version': 'v2_edison_context' if mtype in ('vlm', 'hybrid') else None,
            }

            # Save document-level result
            (out_dir / f'{doc_id}.json').write_text(
                json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
            results.append(output)

        except Exception as e:
            elapsed = round(time.time() - start, 2)
            print(f'ERROR: {e}')
            results.append({
                'document_id': doc_id, 'method': method_name,
                'doc_type': entry.get('doc_type', ''),
                'book_type': entry.get('book_type', ''),
                'known_challenges': entry.get('known_challenges', []),
                'metrics': {'cer': None, 'wer': None},
                'error': str(e), 'runtime_seconds': elapsed,
            })

    return results


# ── Summary ────────────────────────────────────────────────────────────────────

def build_summary(all_results):
    tables_dir = RESULTS_DIR / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Per-document CSV
    rows = []
    for method_name, results in all_results.items():
        for r in results:
            rows.append({
                'document_id': r.get('document_id', ''),
                'method': method_name,
                'doc_type': r.get('doc_type', ''),
                'book_type': r.get('book_type', ''),
                'known_challenges': '|'.join(r.get('known_challenges', [])),
                'cer': r['metrics'].get('cer', ''),
                'wer': r['metrics'].get('wer', ''),
                'runtime_s': r.get('runtime_seconds', ''),
                'error': r.get('error', ''),
            })

    if rows:
        csv_path = tables_dir / 'benchmark_results.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    # Summary by method + challenge
    CHALLENGES = ['handwriting', 'typed', 'marginal_note', 'faded', 'crossout', 'insertion', 'long_document']
    summary = {}

    for method_name, results in all_results.items():
        valid = [r for r in results if r['metrics'].get('cer') is not None]
        if not valid:
            summary[method_name] = {'total_docs': 0, 'avg_cer': None, 'avg_wer': None, 'by_challenge': {}}
            continue

        avg_cer = sum(r['metrics']['cer'] for r in valid) / len(valid)
        avg_wer = sum(r['metrics']['wer'] for r in valid) / len(valid)
        avg_runtime = sum(r.get('runtime_seconds', 0) for r in valid) / len(valid)

        by_challenge = {}
        for ch in CHALLENGES:
            subset = [r for r in valid if ch in r.get('known_challenges', [])]
            if subset:
                by_challenge[ch] = {
                    'count': len(subset),
                    'avg_cer': round(sum(r['metrics']['cer'] for r in subset) / len(subset), 4),
                    'avg_wer': round(sum(r['metrics']['wer'] for r in subset) / len(subset), 4),
                }

        summary[method_name] = {
            'total_docs': len(valid),
            'avg_cer': round(avg_cer, 4),
            'avg_wer': round(avg_wer, 4),
            'avg_runtime_s': round(avg_runtime, 2),
            'by_challenge': by_challenge,
        }

    (tables_dir / 'evaluation_summary.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    # Print
    print(f'\n{"="*85}')
    print(f'{"Method":<25} {"Type":<8} {"Docs":>5} {"Avg CER":>10} {"Avg WER":>10} {"Avg Time":>10}')
    print(f'{"-"*85}')
    for m, s in summary.items():
        mtype = all_results[m][0].get('method', m) if all_results[m] else m
        t = METHODS.get(m, {}).get('type', '')
        if s['avg_cer'] is not None:
            print(f'{m:<25} {t:<8} {s["total_docs"]:>5} {s["avg_cer"]:>10.4f} {s["avg_wer"]:>10.4f} {s["avg_runtime_s"]:>9.1f}s')
        else:
            print(f'{m:<25} {t:<8} {s["total_docs"]:>5} {"N/A":>10} {"N/A":>10}')
    print(f'{"="*85}')

    print(f'\nBreakdown by challenge:')
    for m, s in summary.items():
        if not s.get('by_challenge'):
            continue
        print(f'\n  {m}:')
        for ch, cs in s['by_challenge'].items():
            print(f'    {ch:<20} n={cs["count"]:>3}  CER={cs["avg_cer"]:.4f}  WER={cs["avg_wer"]:.4f}')

    return summary


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = sys.argv[1:]
    limit = None
    method_order = ['doctr', 'paddleocr-vl', 'qwen3.6-27b', 'qwen3.6-flash', 'llama-4-scout', 'mistral-small-3.2', 'hybrid-doctr-qwen', 'hybrid-paddle-qwen']

    if '--limit' in args:
        limit = int(args[args.index('--limit') + 1])
    if '--methods' in args:
        method_order = args[args.index('--methods') + 1].split(',')

    gt_files = sorted(GT_DIR.glob('*.json'))
    print(f'Benchmark v2: {len(gt_files)} ground truth documents')
    print(f'Methods: {method_order}')
    if limit:
        print(f'Limit: {limit} documents')
    print()

    all_results = {}
    for name in method_order:
        if name not in METHODS:
            print(f'Unknown method: {name}, skipping')
            continue
        info = METHODS[name]
        print(f'Running {name} ({info["model"]})...')
        results = run_method(name, info, gt_files, limit)
        all_results[name] = results
        print()

    build_summary(all_results)


if __name__ == '__main__':
    main()
