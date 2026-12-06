"""Render a readable final architecture figure without changing the handoff diagram."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    ax.set(xlim=(-.1, 11.7), ylim=(-.15, 3.65))
    ax.axis('off')
    boxes = {
        'data': (0, 2.25, 'QASPER /\nSciFact'),
        'chunks': (1.75, 2.25, 'Chunks: 180 words\nOverlap: 30 words'),
        'bm25': (3.6, 2.9, 'BM25\nindex / search'),
        'dense': (3.6, 1.95, 'BGE-M3 / FAISS\nindex / search'),
        'query': (3.6, .35, 'Question'),
        'rrf': (5.4, 2.25, 'RRF\ntop 100 chunks'),
        'gate': (7.2, 2.25, 'Agreement /\nscore-gap gate'),
        'rerank': (8.45, 1.05, 'Cross-encoder\ntop 50 chunks'),
        'context': (10.05, 2.25, 'Final top 10\ncontext + IDs'),
        'qwen': (10.05, 0, 'Cited answer\nQwen3 / Ollama'),
        'metrics': (7.2, 0, 'Retrieval / QA\nevaluation'),
        'gold': (5.4, 0, 'Gold labels\nevaluation only'),
    }
    width, height = 1.45, .65
    for name, (x, y, label) in boxes.items():
        color = '#fff1dd' if name == 'gold' else '#edf3fa'
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle='round,pad=.035',
                                   linewidth=.9, facecolor=color, edgecolor='#345877'))
        ax.text(x + width / 2, y + height / 2, label, ha='center', va='center',
                fontsize=7.1 if name == 'chunks' else 7.7)

    def point(name, edge):
        x, y, _ = boxes[name]
        return {'left': (x, y + height/2), 'right': (x + width, y + height/2),
                'top': (x + width/2, y + height), 'bottom': (x + width/2, y)}[edge]

    def link(a, b, start='right', end='left', style='solid'):
        ax.add_patch(FancyArrowPatch(point(a, start), point(b, end), arrowstyle='-|>',
                                    mutation_scale=8, linewidth=.85, linestyle=style, color='#40566c'))

    for a, b in [('data', 'chunks'), ('chunks', 'bm25'), ('chunks', 'dense'),
                 ('bm25', 'rrf'), ('dense', 'rrf'), ('rrf', 'gate'), ('gate', 'context'),
                 ('gold', 'metrics'), ('qwen', 'metrics')]:
        link(a, b, 'left' if a == 'qwen' else 'right', 'right' if a == 'qwen' else 'left')
    # Route the query-to-BM25 edge outside the dense box so it crosses no text.
    query_top = point('query', 'top')
    bm25_left = point('bm25', 'left')
    ax.plot([query_top[0], 3.35, 3.35], [query_top[1], query_top[1], bm25_left[1]],
            color='#40566c', linewidth=.85)
    ax.add_patch(FancyArrowPatch((3.35, bm25_left[1]), bm25_left, arrowstyle='-|>',
                                mutation_scale=8, linewidth=.85, color='#40566c'))
    link('query', 'dense', 'top', 'bottom')
    link('gate', 'rerank', 'bottom', 'top')
    link('rerank', 'context', 'right', 'bottom')
    link('context', 'qwen', 'bottom', 'top')
    link('gate', 'metrics', 'bottom', 'top', 'dashed')
    ax.text(9.35, 2.74, 'skip', ha='center', fontsize=7, color='#40566c')
    ax.text(8.75, 1.78, 'rerank', ha='center', fontsize=7, color='#40566c')
    output = Path(__file__).resolve().parents[1] / 'docs/report/figures'
    output.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf', 'png'):
        fig.savefig(output / f'architecture-final.{extension}', dpi=220, bbox_inches='tight', pad_inches=.02)
    plt.close(fig)


if __name__ == '__main__':
    main()
