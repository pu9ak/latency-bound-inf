"""Nsight Compute repeats side by side: each kernel group's values in every repeat of a condition.

    uv run python visualizer/scripts/ncu_spread.py <ncu_memory.py CSV>

A condition is the repeat name without its run tag (alone-r1-cold and alone-r2-cold are
"alone ... cold"). For each condition and kernel group it prints L2 hit rate, memory stall share
and time in each repeat, and the largest difference between repeats. Two repeats give a range,
not a confidence interval.
"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from visualizer.ncu import derived, inconsistent  # noqa: E402

TEXT = {"repeat", "cell", "mode", "counter_scope", "group", "stream_label", "kernel_name", "bundle"}


def show(vals: list[tuple], i: int, digits: int) -> str:
    """Field i of every repeat, and half the range when at least two are known."""
    xs = [v[i] for v in vals]
    text = " / ".join("?" if x is None else f"{x:.{digits}f}" for x in xs)
    known = [x for x in xs if x is not None]
    if len(known) < 2:
        return text
    return text + f" (±{(max(known) - min(known)) / 2:.{digits}f})"


def main() -> None:
    rows = []
    for r in csv.DictReader(open(sys.argv[1])):
        rows.append({k: (v if k in TEXT else (float(v) if v not in ("", None) else None))
                     for k, v in r.items()})  # fmt: skip
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        condition = re.sub(r"-r\d+-", "-", r["repeat"].split("-", 2)[2])  # drop date-time and rN
        bad = inconsistent(r)
        d = derived(r)
        by[condition][r["group"]].append((
            r["repeat"].split("-")[1], None if bad else r["l2_hit_pct"], d["memory_stall_pct"],
            d["time_ms"],
        ))  # fmt: skip
    for condition, groups in sorted(by.items()):
        print(f"== {condition}")
        print(f"{'group':34} {'L2 hit % per repeat':>22} {'mem stall %':>16} {'ms':>20}")
        for group, vals in groups.items():
            print(f"{group[:34]:34} {show(vals, 1, 1):>22} {show(vals, 2, 1):>16} "
                  f"{show(vals, 3, 3):>20}")  # fmt: skip


if __name__ == "__main__":
    main()
