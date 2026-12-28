"""Median over rounds of each arm, and the paired change per round with a 95% bootstrap interval.

uv run python results/2026-12-24-memory-isolation-5-main-experiment/paired.py FOLDER
"""

import sys
from pathlib import Path

import numpy as np

from harness import isolation

PAIRS = [
    ("cameras", "llama-A3", "llama-A1"),
    ("cameras", "llama-A3-20sm", "llama-A1"),
    ("cameras", "llama-A5", "llama-A1"),
    ("cameras", "llama-A6", "llama-A1"),
    ("cameras", "llama-A6", "llama-A3"),
    ("LLM", "llama-A3", "llama-A2"),
    ("LLM", "llama-A4", "llama-A2"),
    ("LLM", "llama-A3", "llama-A4"),
    ("LLM", "llama-A6", "llama-A2"),
    ("LLM", "llama-A3-20sm", "llama-A2-20sm"),
]
COLUMNS = {"cameras": ("epoch_p50", "epoch_p99"), "LLM": ("latency_p50", "latency_p99")}

for undisturbed in (False, True):
    rows = {(r["cell"], r["block"]): r for r in isolation.summaries(Path(sys.argv[1]), undisturbed)}
    print("\nundisturbed runs only" if undisturbed else "all runs")
    for who, arm, base in PAIRS:
        blocks = sorted({b for c, b in rows if c == arm} & {b for c, b in rows if c == base})
        text = f"  {who:8}{arm.removeprefix('llama-'):8} vs {base.removeprefix('llama-'):8}"
        text += f" n={len(blocks):2}"
        for column in COLUMNS[who]:
            a = np.array([rows[arm, b][column] for b in blocks])
            z = np.array([rows[base, b][column] for b in blocks])
            if len(blocks) < 2:
                continue
            d = 100 * (a / z - 1)
            draws = np.random.default_rng(0).choice(d, (10000, len(d)))
            low, high = np.percentile(np.median(draws, axis=1), [2.5, 97.5])
            text += (
                f" | {column[-3:]} {np.median(z):7.1f} -> {np.median(a):7.1f} ms"
                f" {np.median(d):+6.1f}% [{low:+.1f}, {high:+.1f}]"
            )
        print(text)
