"""Recreate report figures from task 1 and task 2 outputs, without model weights."""
import json

import numpy as np
from matplotlib.figure import Figure

from common import OUT

BLUE = '#115f85'
RED = '#bb431e'


def clustering(folder):
    result = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))['resnet18']
    matrix = np.asarray(result['counts'])
    fig = Figure(figsize=(4.1, 3.1), layout='constrained')
    ax = fig.subplots()
    ax.imshow(matrix, cmap='Blues', vmin=0, vmax=matrix.max())
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha='center', va='center', fontsize=9,
                color='white' if count > matrix.max() / 2 else '#617383')
    ax.set_xticks(range(matrix.shape[1]), [f'C{i}' for i in result['cluster_ids']])
    ax.set_yticks(range(len(matrix)), result['classes'])
    ax.set_xlabel('Cluster ID after column permutation')
    ax.tick_params(length=0, pad=5, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(folder / 'clusters.png', dpi=250)


def anomaly(folder):
    metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    fig = Figure(figsize=(4.1, 3.15), layout='constrained')
    axes = fig.subplots(2, 1)
    for ax, (category, methods) in zip(axes, metrics.items()):
        method = methods['selected']
        rows = np.genfromtxt(folder / f'{category}.csv', delimiter=',', skip_header=1,
                             usecols=(1, 2 if method == 'global' else 3))
        threshold = methods[method]['threshold']
        for label, color in enumerate([BLUE, RED]):
            scores = np.sort(rows[rows[:, 0] == label, 1])
            ax.scatter(scores, np.linspace(0.06, 0.94, len(scores)), s=12, color=color,
                       alpha=0.85, label=['Good', 'Bad'][label])
        ax.axvline(threshold, color='#303a46', linewidth=1, linestyle='--', label='Cutoff')
        ax.set_title(f'{category.capitalize()} ({method})   /   cutoff {threshold:.4f}', loc='left',
                     fontsize=10, fontweight='bold', color='#163d54')
        ax.set_yticks([])
        ax.tick_params(axis='x', labelsize=8)
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.grid(axis='x', linewidth=0.4, alpha=0.4)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel('Anomaly score', fontsize=9)
    axes[0].legend(fontsize=8, frameon=False, ncol=3, loc='lower center',
                   bbox_to_anchor=(0.5, 1.2), handlelength=1, columnspacing=0.9)
    fig.savefig(folder / 'scores.png', dpi=250)


def draw():
    clustering(OUT / 'task1')
    anomaly(OUT / 'task2')


if __name__ == '__main__':
    draw()
