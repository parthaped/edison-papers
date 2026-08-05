"""
Generate benchmark comparison plots. Saves to results/plots/.
"""

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE / 'results'
PLOTS_DIR = RESULTS_DIR / 'plots'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

summary = json.loads((RESULTS_DIR / 'tables' / 'evaluation_summary.json').read_text())

METHODS = list(summary.keys())
LABELS = {'doctr': 'docTR\n(OCR)', 'paddleocr-vl': 'PaddleOCR\nVL-1.6', 'qwen3.6-27b': 'Qwen3.6\n27B', 'qwen3.6-flash': 'Qwen3.6\nFlash', 'llama-4-scout': 'Llama 4\nScout', 'mistral-small-3.2': 'Mistral\nSmall 3.2', 'hybrid-doctr-qwen': 'Hybrid\ndocTR+Qwen', 'hybrid-paddle-qwen': 'Hybrid\nPaddle+Qwen'}
COLORS = {'doctr': '#e74c3c', 'paddleocr-vl': '#e67e22', 'qwen3.6-27b': '#3498db', 'qwen3.6-flash': '#2ecc71', 'llama-4-scout': '#f39c12', 'mistral-small-3.2': '#1abc9c', 'hybrid-doctr-qwen': '#9b59b6', 'hybrid-paddle-qwen': '#8e44ad'}
CHALLENGES = ['handwriting', 'typed', 'marginal_note', 'faded', 'crossout', 'insertion', 'long_document']
CH_LABELS = {'handwriting': 'Handwriting', 'typed': 'Typed', 'marginal_note': 'Marginal\nNotes', 'faded': 'Faded', 'crossout': 'Crossout', 'insertion': 'Insertion', 'long_document': 'Long Doc'}


def plot_overall():
    """Bar chart comparing overall CER and WER."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    x = np.arange(len(METHODS))
    width = 0.6

    cer_vals = [summary[m]['avg_cer'] for m in METHODS]
    wer_vals = [summary[m]['avg_wer'] for m in METHODS]
    colors = [COLORS[m] for m in METHODS]
    # Flatten two-line labels to single-line so rotated ticks don't collide
    labels = [LABELS[m].replace('\n', ' ') for m in METHODS]

    bars1 = ax1.bar(x, cer_vals, width, color=colors)
    ax1.set_ylabel('Character Error Rate (CER)', fontsize=12)
    ax1.set_title('Overall CER by Method', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9, rotation=30, ha='right')
    ax1.set_ylim(0, max(cer_vals) * 1.3)
    for bar, val in zip(bars1, cer_vals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    bars2 = ax2.bar(x, wer_vals, width, color=colors)
    ax2.set_ylabel('Word Error Rate (WER)', fontsize=12)
    ax2.set_title('Overall WER by Method', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9, rotation=30, ha='right')
    ax2.set_ylim(0, max(wer_vals) * 1.3)
    for bar, val in zip(bars2, wer_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    fig.suptitle('Edison Papers Transcription Benchmark — Overall Results\n(Outlier documents excluded)',
                 fontsize=13, y=1.03)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / 'overall_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  -> overall_comparison.png')


def plot_by_challenge():
    """Grouped bar chart showing CER by challenge type for each method."""
    fig, ax = plt.subplots(figsize=(14, 6))

    x = np.arange(len(CHALLENGES))
    n = len(METHODS)
    width = 0.18
    offsets = np.linspace(-(n-1)*width/2, (n-1)*width/2, n)

    for i, method in enumerate(METHODS):
        vals = []
        for ch in CHALLENGES:
            ch_data = summary[method]['by_challenge'].get(ch)
            vals.append(ch_data['avg_cer'] if ch_data else 0)
        bars = ax.bar(x + offsets[i], vals, width, label=LABELS[method].replace('\n', ' '),
                      color=COLORS[method], alpha=0.85)

    ax.set_ylabel('Character Error Rate (CER)', fontsize=12)
    ax.set_title('CER by Document Challenge Type', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([CH_LABELS[c] for c in CHALLENGES], fontsize=10)
    ax.legend(fontsize=10, loc='upper right')
    ax.set_ylim(0, 0.8)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / 'cer_by_challenge.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  -> cer_by_challenge.png')


def plot_heatmap():
    """Heatmap of CER: methods vs challenge types."""
    fig, ax = plt.subplots(figsize=(10, 4))

    data = []
    for method in METHODS:
        row = []
        for ch in CHALLENGES:
            ch_data = summary[method]['by_challenge'].get(ch)
            row.append(ch_data['avg_cer'] if ch_data else float('nan'))
        data.append(row)

    data = np.array(data)
    im = ax.imshow(data, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=0.7)

    ax.set_xticks(range(len(CHALLENGES)))
    ax.set_xticklabels([CH_LABELS[c] for c in CHALLENGES], fontsize=10)
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([LABELS[m].replace('\n', ' ') for m in METHODS], fontsize=10)

    for i in range(len(METHODS)):
        for j in range(len(CHALLENGES)):
            val = data[i, j]
            if not np.isnan(val):
                color = 'white' if val > 0.4 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=10,
                        fontweight='bold', color=color)

    ax.set_title('CER Heatmap: Method vs Challenge Type', fontsize=14, fontweight='bold')
    fig.colorbar(im, ax=ax, label='CER', shrink=0.8)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / 'cer_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  -> cer_heatmap.png')


def plot_per_doc_scatter():
    """Scatter plot of per-document CER for VLM methods."""
    fig, ax = plt.subplots(figsize=(12, 5))

    # Load per-doc CSV
    import csv
    rows = []
    with open(RESULTS_DIR / 'tables' / 'benchmark_results.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['outlier'] == 'True' or not r['cer']:
                continue
            rows.append(r)

    for method in ['qwen3.6-27b', 'qwen3.6-flash', 'llama-4-scout', 'mistral-small-3.2', 'paddleocr-vl']:
        method_rows = [r for r in rows if r['method'] == method]
        method_rows.sort(key=lambda r: float(r['cer']))
        x = range(len(method_rows))
        y = [float(r['cer']) for r in method_rows]
        ax.scatter(x, y, label=LABELS[method].replace('\n', ' '), color=COLORS[method],
                   alpha=0.7, s=50)

    ax.set_ylabel('Character Error Rate (CER)', fontsize=12)
    ax.set_xlabel('Documents (sorted by CER)', fontsize=12)
    ax.set_title('Per-Document CER Distribution — VLM Models', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.axhline(y=0.1, color='green', linestyle='--', alpha=0.5, label='CER=0.1 (excellent)')
    ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='CER=0.5 (moderate)')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 0.85)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / 'per_doc_cer_scatter.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  -> per_doc_cer_scatter.png')


def _exp_radial_scale(v, k=3.0):
    """Maps a [0, 1] score onto [0, 1] radial position with exponential (not linear) growth:
    f(0)=0, f(1)=1, and the derivative increases with v. Most methods' per-challenge scores
    (1 - CER) cluster in a narrow high band (roughly 0.7-0.95), where a plain linear radius
    barely separates them visually; this spreads that cluster out near the rim while
    compressing the low-value region near center, so real performance gaps between methods
    are actually visible rather than all lines overlapping near the edge."""
    return (np.exp(k * v) - 1) / (np.exp(k) - 1)


def plot_method_radar():
    """Radar chart showing method strengths across challenge types. Radial axis is exponential
    (see _exp_radial_scale), not linear -- gridlines are labeled with the underlying 1-CER value
    at each transformed radius so the nonlinear spacing is still readable."""
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    categories = [CH_LABELS[c] for c in CHALLENGES]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    for method in METHODS:
        vals = []
        for ch in CHALLENGES:
            ch_data = summary[method]['by_challenge'].get(ch)
            # Invert: lower CER = better, so use 1 - CER for radar
            raw = 1 - ch_data['avg_cer'] if ch_data else 0
            vals.append(_exp_radial_scale(max(raw, 0)))
        vals += vals[:1]
        ax.plot(angles, vals, 'o-', linewidth=2, label=LABELS[method].replace('\n', ' '),
                color=COLORS[method])
        ax.fill(angles, vals, alpha=0.1, color=COLORS[method])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 1)
    # Gridlines at meaningful 1-CER values, placed at their exponentially-scaled radius --
    # the labels stay in the original (linear, interpretable) units even though the rings
    # they sit on are not evenly spaced.
    tick_vals = [0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
    ax.set_yticks([_exp_radial_scale(v) for v in tick_vals])
    ax.set_yticklabels([f'{v:.2f}' for v in tick_vals], fontsize=7)
    ax.set_title('Method Strengths by Challenge\n(higher = better, 1-CER, exponential scale)',
                 fontsize=13, fontweight='bold', y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / 'method_radar.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  -> method_radar.png')


if __name__ == '__main__':
    print('Generating plots...')
    plot_overall()
    plot_by_challenge()
    plot_heatmap()
    plot_per_doc_scatter()
    plot_method_radar()
    print(f'\nAll plots saved to {PLOTS_DIR}/')