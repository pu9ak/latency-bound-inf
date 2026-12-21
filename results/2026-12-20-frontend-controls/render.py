"""Readable process CPU and disjoint elapsed-stage plots from a completed analysis."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ARMS = ['compressed-base64', 'uncompressed-base64', 'uncompressed-binary']
LABELS = ['Original PNG\nbase64 / JSON', 'Uncompressed PNG\nbase64 / JSON', 'Uncompressed PNG\nbinary envelope']
COLORS = ['#4775A8', '#D48B35', '#228776']


def save(fig, destination, name):
    fig.savefig(destination/(name+'.png'), dpi=180, bbox_inches='tight', facecolor='white')
    fig.savefig(destination/(name+'.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    data = json.loads((args.stage/'analysis.json').read_text())
    arms = [a for a in ARMS if a in data['conditions']]
    labels = [LABELS[ARMS.index(a)] for a in arms]
    colors = [COLORS[ARMS.index(a)] for a in arms]
    out = args.stage/'figures'; out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric, title in zip(axes, ['client_process_cpu_ms', 'server_process_cpu_ms'],
                               ['Python client process', 'Native llama-server process'], strict=True):
        x = np.arange(len(arms))
        p50 = [data['conditions'][a]['metrics'][metric]['p50_ms'] for a in arms]
        p99 = [data['conditions'][a]['metrics'][metric]['p99_ms'] for a in arms]
        ax.bar(x-.17, p50, width=.32, color=colors, alpha=.45, label='median')
        ax.bar(x+.17, p99, width=.32, color=colors, label='observed p99')
        for i, (m, t) in enumerate(zip(p50, p99, strict=True)):
            ax.text(i-.17, m, f'{m:.1f}', ha='center', va='bottom', fontsize=10)
            ax.text(i+.17, t, f'{t:.1f}', ha='center', va='bottom', fontsize=10)
        ax.set_xticks(x, labels, fontsize=9); ax.set_ylabel('CPU time during one request (ms)')
        ax.set_title(title); ax.set_ylim(0, max(p99)*1.22); ax.grid(axis='y', alpha=.15)
        ax.legend(frameon=False, fontsize=9)
    n = data['conditions'][arms[0]]['scheduled']
    fig.suptitle(f'CPU cost by process · {n} requests per path', fontsize=16, fontweight='bold', y=1.03)
    fig.text(.5, -.045, 'Same pixels, prompt and answers. CPU counters exclude time spent merely waiting for the GPU.\nBars are separate process measurements; their p99 values must not be added.', ha='center', fontsize=10)
    fig.tight_layout(); save(fig, out, 'cpu-by-process')

    components = [
        ('upload_and_framework_ms', 'Upload / HTTP framework', '#99AEC8'),
        ('request_parsing_ms', 'Request parsing', '#4775A8'),
        ('chat_and_media_ms', 'Chat + media handling', '#7C91AB'),
        ('png_decode_ms', 'PNG decoding', '#D48B35'),
        ('other', 'Other setup + response', '#A4A9B0'),
    ]
    fig, ax = plt.subplots(figsize=(11, 5))
    left = np.zeros(len(arms))
    for key, label, color in components:
        values = []
        for a in arms:
            metric = data['conditions'][a]['metrics']
            if key == 'other':
                value = metric['outside_engine_ms']['mean_ms']-sum(metric[k]['mean_ms'] for k, _, _ in components if k != 'other')
            else:
                value = metric[key]['mean_ms']
            values.append(value)
        ax.barh(np.arange(len(arms)), values, left=left, color=color, height=.6, label=label)
        for i, value in enumerate(values):
            if value >= 3:
                ax.text(left[i]+value/2, i, f'{value:.1f}', ha='center', va='center', fontsize=10, color='white' if color in ('#4775A8', '#7C91AB') else '#20252C')
        left += values
    for i, total in enumerate(left):
        ax.text(total+1, i, f'{total:.1f} ms', va='center', fontsize=11, fontweight='bold')
    ax.set_yticks(np.arange(len(arms)), labels); ax.invert_yaxis()
    ax.set_xlabel('Mean elapsed time outside the decoded-RGB inference boundary (ms)')
    ax.set_xlim(0, max(left)*1.2); ax.grid(axis='x', alpha=.15)
    ax.set_title('Where the request spends time outside inference', fontsize=16, pad=18)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncol=3, frameon=False, fontsize=9)
    fig.text(.5, -.075, 'Mean disjoint intervals add to the observed gap. Nested base64 is counted within chat handling.\nUpload / framework and response / client remain combined measurements.', ha='center', fontsize=10)
    fig.tight_layout(); save(fig, out, 'outside-engine-stages')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric, title in zip(axes, ['png_decode_thread_cpu_ms', 'server_process_cpu_ms'],
                               ['PNG decoder CPU tail', 'Whole native-process CPU tail'], strict=True):
        for a, label, color in zip(arms, labels, colors, strict=True):
            x = np.sort([r[metric] for r in data['request_rows'] if r['arm'] == a])
            y = (np.arange(len(x))+1)/len(x)
            ax.plot(x, y, color=color, lw=2, label=label.replace('\n', ' '))
        ax.set_xlabel('CPU time per request (ms)'); ax.set_ylabel('Fraction of measured requests')
        ax.set_title(title); ax.set_ylim(0, 1.02); ax.grid(alpha=.15)
        ax.axhline(.99, color='#777', lw=.7, ls=':')
    axes[1].legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('PNG decoding and whole-process CPU variance', fontsize=16, fontweight='bold', y=1.03)
    fig.text(.5, -.045, 'Recompression also changes encoded byte count. The binary control retains the same PNG bytes.\nObserved distributions at n=100 do not establish a population p99 bound.', ha='center', fontsize=10)
    fig.tight_layout(); save(fig, out, 'decoder-and-process-tails')


if __name__ == '__main__':
    main()
