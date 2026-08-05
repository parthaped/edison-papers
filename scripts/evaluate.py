"""
Stage 3: Evaluation — error analysis, tables, and summary report.
Reads outputs from all methods, computes metrics, generates results.

Usage: python scripts/evaluate.py
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
GT_DIR = BASE / 'data' / 'benchmark' / 'benchmark_v0' / 'ground_truth'
OUTPUTS_DIR = BASE / 'outputs'
RESULTS_DIR = BASE / 'results'

# Documents with known ground-truth/image mismatch — exclude from aggregates
OUTLIER_IDS = {'fp0512', 'PM890910B-1'}

METHODS = {
    'doctr': OUTPUTS_DIR / 'ocr' / 'doctr',
    'qwen3.6-27b': OUTPUTS_DIR / 'vlm' / 'qwen3.6-27b',
    'qwen3.6-flash': OUTPUTS_DIR / 'vlm' / 'qwen3.6-flash',
    'llama-4-scout': OUTPUTS_DIR / 'vlm' / 'llama-4-scout',
    'mistral-small-3.2': OUTPUTS_DIR / 'vlm' / 'mistral-small-3.2',
    'paddleocr-vl': OUTPUTS_DIR / 'ocr' / 'paddleocr-vl',
    'hybrid-doctr-qwen': OUTPUTS_DIR / 'hybrid' / 'hybrid-doctr-qwen',
    'hybrid-paddle-qwen': OUTPUTS_DIR / 'hybrid' / 'hybrid-paddle-qwen',
}

CHALLENGES = ['handwriting', 'typed', 'marginal_note', 'faded', 'crossout', 'insertion', 'long_document']


def load_results():
    """Load all method outputs matched to ground truth."""
    # Load ground truth
    gt_map = {}
    for f in GT_DIR.glob('*.json'):
        d = json.loads(f.read_text(encoding='utf-8'))
        gt_map[d['id']] = d
        gt_map[f.stem] = d

    # Load method outputs
    all_results = {}
    for method, out_dir in METHODS.items():
        results = []
        if not out_dir.exists():
            continue
        for f in sorted(out_dir.glob('*.json')):
            d = json.loads(f.read_text(encoding='utf-8'))
            # The runner caches per-page predictions in the same directory for resume support.
            # Those carry no 'metrics' and are not documents -- only doc-level records are scored.
            if 'metrics' not in d:
                continue
            doc_id = d.get('document_id', f.stem)
            d['_is_outlier'] = doc_id in OUTLIER_IDS
            results.append(d)
        all_results[method] = results
    return all_results


def compute_summary(all_results):
    """Compute per-method and per-challenge averages, excluding outliers."""
    summary = {}
    for method, results in all_results.items():
        valid = [r for r in results
                 if r['metrics'].get('cer') is not None and not r['_is_outlier']]
        if not valid:
            continue

        avg_cer = sum(r['metrics']['cer'] for r in valid) / len(valid)
        avg_wer = sum(r['metrics']['wer'] for r in valid) / len(valid)
        best = min(valid, key=lambda r: r['metrics']['cer'])
        worst = max(valid, key=lambda r: r['metrics']['cer'])

        by_challenge = {}
        for ch in CHALLENGES:
            subset = [r for r in valid if ch in r.get('known_challenges', [])]
            if subset:
                by_challenge[ch] = {
                    'count': len(subset),
                    'avg_cer': round(sum(r['metrics']['cer'] for r in subset) / len(subset), 4),
                    'avg_wer': round(sum(r['metrics']['wer'] for r in subset) / len(subset), 4),
                }

        # Cost and token tracking
        total_cost = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        for r in valid:
            usage = r.get('usage', {})
            if isinstance(usage, dict):
                total_cost += usage.get('cost', 0) or 0
                total_prompt_tokens += usage.get('prompt_tokens', 0) or 0
                total_completion_tokens += usage.get('completion_tokens', 0) or 0

        summary[method] = {
            'total_docs': len(valid),
            'avg_cer': round(avg_cer, 4),
            'avg_wer': round(avg_wer, 4),
            'best_doc': {'id': best['document_id'], 'cer': best['metrics']['cer']},
            'worst_doc': {'id': worst['document_id'], 'cer': worst['metrics']['cer']},
            'total_cost_usd': round(total_cost, 4),
            'total_prompt_tokens': total_prompt_tokens,
            'total_completion_tokens': total_completion_tokens,
            'by_challenge': by_challenge,
        }
    return summary


def write_per_doc_csv(all_results):
    """Write per-document results CSV."""
    tables_dir = RESULTS_DIR / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for method, results in all_results.items():
        for r in results:
            usage = r.get('usage', {})
            if not isinstance(usage, dict):
                usage = {}
            rows.append({
                'document_id': r.get('document_id', ''),
                'method': method,
                'doc_type': r.get('doc_type', ''),
                'book_type': r.get('book_type', ''),
                'page_count': r.get('page_count', 1),
                'known_challenges': '|'.join(r.get('known_challenges', [])),
                'cer': r['metrics'].get('cer', ''),
                'wer': r['metrics'].get('wer', ''),
                'prompt_tokens': usage.get('prompt_tokens', ''),
                'completion_tokens': usage.get('completion_tokens', ''),
                'cost_usd': usage.get('cost', ''),
                'gt_length': len(r.get('ground_truth', '')),
                'pred_length': len(r.get('prediction', '')),
                'outlier': r.get('_is_outlier', False),
                'runtime_s': r.get('runtime_seconds', ''),
                'error': r.get('error', ''),
            })

    csv_path = tables_dir / 'benchmark_results.csv'
    if rows:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return csv_path


def write_error_analysis(all_results):
    """Analyze error patterns and write error analysis."""
    analysis_dir = RESULTS_DIR / 'error_analysis'
    analysis_dir.mkdir(parents=True, exist_ok=True)

    report = []
    report.append('# Error Analysis Report\n')

    # Outlier analysis
    report.append('## Outlier Documents\n')
    report.append('The following documents are excluded from aggregate metrics due to')
    report.append('ground truth / image content mismatch:\n')
    for method, results in all_results.items():
        for r in results:
            if r.get('_is_outlier'):
                doc_id = r.get('document_id', '')
                cer = r['metrics'].get('cer', 'N/A')
                gt_len = len(r.get('ground_truth', ''))
                pred_len = len(r.get('prediction', ''))
                report.append(f'- **{doc_id}** ({method}): CER={cer}, GT={gt_len} chars, Pred={pred_len} chars')
        break
    report.append('')
    report.append('**Root cause**: fp0512 and PM890910B-1 images contain French newspaper')
    report.append('text surrounding a short English note. VLMs correctly transcribe the full')
    report.append('visible text, but ground truth only covers the English portion.\n')

    # Failed documents
    report.append('## Failed Transcriptions\n')
    for method, results in all_results.items():
        failures = [r for r in results if r['metrics'].get('cer') is None]
        if failures:
            report.append(f'**{method}**: {len(failures)} failures')
            for r in failures:
                report.append(f'  - {r.get("document_id", "")}: {r.get("error", "unknown")}')
            report.append('')

    # High-error documents (CER > 0.8, excluding outliers)
    report.append('## High-Error Documents (CER > 0.8)\n')
    for method, results in all_results.items():
        high_err = [r for r in results
                    if r['metrics'].get('cer') is not None
                    and r['metrics']['cer'] > 0.8
                    and not r.get('_is_outlier')]
        if high_err:
            report.append(f'**{method}** ({len(high_err)} docs):')
            for r in sorted(high_err, key=lambda x: -x['metrics']['cer']):
                challenges = ', '.join(r.get('known_challenges', []))
                report.append(f'  - {r["document_id"]}: CER={r["metrics"]["cer"]:.3f} [{challenges}]')
            report.append('')

    # Best performing documents (CER < 0.1)
    report.append('## Best Performing Documents (CER < 0.1)\n')
    for method, results in all_results.items():
        best = [r for r in results
                if r['metrics'].get('cer') is not None
                and r['metrics']['cer'] < 0.1
                and not r.get('_is_outlier')]
        if best:
            report.append(f'**{method}** ({len(best)} docs):')
            for r in sorted(best, key=lambda x: x['metrics']['cer']):
                challenges = ', '.join(r.get('known_challenges', []))
                report.append(f'  - {r["document_id"]}: CER={r["metrics"]["cer"]:.3f} [{challenges}]')
            report.append('')

    # Challenge-specific patterns
    report.append('## Challenge-Specific Observations\n')
    for ch in CHALLENGES:
        report.append(f'### {ch.replace("_", " ").title()}\n')
        for method, results in all_results.items():
            valid = [r for r in results
                     if ch in r.get('known_challenges', [])
                     and r['metrics'].get('cer') is not None
                     and not r.get('_is_outlier')]
            if valid:
                avg = sum(r['metrics']['cer'] for r in valid) / len(valid)
                report.append(f'- {method}: avg CER={avg:.3f} (n={len(valid)})')
        report.append('')

    report_text = '\n'.join(report)
    (analysis_dir / 'error_analysis.md').write_text(report_text, encoding='utf-8')
    return report_text


def write_evaluation_summary(summary):
    """Write the main evaluation summary table."""
    tables_dir = RESULTS_DIR / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)

    (tables_dir / 'evaluation_summary.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    # Also write a markdown table
    lines = ['# Benchmark Evaluation Summary\n']
    lines.append('*Outlier documents (fp0512, PM890910B-1) excluded from all averages.*\n')

    # Main table
    lines.append('## Overall Results\n')
    lines.append('| Method | Type | Docs | Avg CER | Avg WER | Best (CER) | Worst (CER) | Total Cost | Prompt Tokens | Completion Tokens |')
    lines.append('|--------|------|------|---------|---------|------------|-------------|------------|---------------|-------------------|')

    method_types = {'doctr': 'OCR', 'paddleocr-vl': 'OCR-VL', 'qwen3.6-27b': 'VLM', 'qwen3.6-flash': 'VLM', 'llama-4-scout': 'VLM', 'mistral-small-3.2': 'VLM', 'hybrid-doctr-qwen': 'Hybrid', 'hybrid-paddle-qwen': 'Hybrid'}
    for method, stats in summary.items():
        mtype = method_types.get(method, '')
        best = f'{stats["best_doc"]["id"]} ({stats["best_doc"]["cer"]:.3f})'
        worst = f'{stats["worst_doc"]["id"]} ({stats["worst_doc"]["cer"]:.3f})'
        cost = f'${stats["total_cost_usd"]:.4f}' if stats['total_cost_usd'] > 0 else 'local'
        pt = f'{stats["total_prompt_tokens"]:,}' if stats['total_prompt_tokens'] > 0 else '-'
        ct = f'{stats["total_completion_tokens"]:,}' if stats['total_completion_tokens'] > 0 else '-'
        lines.append(f'| {method} | {mtype} | {stats["total_docs"]} | {stats["avg_cer"]:.4f} | {stats["avg_wer"]:.4f} | {best} | {worst} | {cost} | {pt} | {ct} |')
    lines.append('')

    # Challenge breakdown table
    lines.append('## Results by Challenge Type\n')
    lines.append('| Challenge | ' + ' | '.join(f'{m} CER' for m in summary) + ' |')
    lines.append('|-----------|' + '|'.join(['-----------'] * len(summary)) + '|')

    for ch in CHALLENGES:
        row = f'| {ch} |'
        for method, stats in summary.items():
            ch_stats = stats['by_challenge'].get(ch)
            if ch_stats:
                row += f' {ch_stats["avg_cer"]:.3f} (n={ch_stats["count"]}) |'
            else:
                row += ' — |'
        lines.append(row)
    lines.append('')

    # Key findings
    lines.append('## Key Findings\n')

    best_method = min(summary.items(), key=lambda x: x[1]['avg_cer'])
    lines.append(f'1. **Best overall method**: {best_method[0]} (CER={best_method[1]["avg_cer"]:.4f})')

    # Best for handwriting
    hw_best = None
    for method, stats in summary.items():
        hw = stats['by_challenge'].get('handwriting')
        if hw and (hw_best is None or hw['avg_cer'] < hw_best[1]):
            hw_best = (method, hw['avg_cer'])
    if hw_best:
        lines.append(f'2. **Best for handwriting**: {hw_best[0]} (CER={hw_best[1]:.4f})')

    # Best for typed
    typed_best = None
    for method, stats in summary.items():
        t = stats['by_challenge'].get('typed')
        if t and (typed_best is None or t['avg_cer'] < typed_best[1]):
            typed_best = (method, t['avg_cer'])
    if typed_best:
        lines.append(f'3. **Best for typed text**: {typed_best[0]} (CER={typed_best[1]:.4f})')

    # Best for faded
    faded_best = None
    for method, stats in summary.items():
        fd = stats['by_challenge'].get('faded')
        if fd and (faded_best is None or fd['avg_cer'] < faded_best[1]):
            faded_best = (method, fd['avg_cer'])
    if faded_best:
        lines.append(f'4. **Best for faded documents**: {faded_best[0]} (CER={faded_best[1]:.4f})')

    lines.append(f'5. **docTR (local OCR)** is fast but struggles with handwriting and layout')
    lines.append(f'6. **Hybrid (docTR + VLM)** does not consistently outperform standalone VLM')
    lines.append('')

    md_text = '\n'.join(lines)
    (tables_dir / 'evaluation_summary.md').write_text(md_text, encoding='utf-8')
    return md_text


def main():
    print('Loading results...')
    all_results = load_results()

    print('Computing summary (excluding outliers)...')
    summary = compute_summary(all_results)

    print('Writing per-document CSV...')
    csv_path = write_per_doc_csv(all_results)
    print(f'  -> {csv_path}')

    print('Writing evaluation summary...')
    md = write_evaluation_summary(summary)
    print(md)

    print('Writing error analysis...')
    error_report = write_error_analysis(all_results)
    print(error_report)

    print('\nDone. Results in results/tables/ and results/error_analysis/')


if __name__ == '__main__':
    main()
