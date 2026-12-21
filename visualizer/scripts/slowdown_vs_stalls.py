"""Do the kernel groups that wait more for memory slow down more? (#19 E4, E6)

    uv run python visualizer/scripts/slowdown_vs_stalls.py <bundle A> <bundle B> <ncu CSV> \
        [--repeat SUBSTR]

For each kernel group in the Nsight Compute CSV (scripts/ncu_memory.py --csv) with time in both
captures: the slowdown from A to B (ms per frame, compare.py's median of per-frame unions) and the
group's memory stall share from the chosen repeat (default: the cold, alone repeats). Prints the
table and Spearman's rank correlation between the two columns, with n. With 10 groups a rank
correlation is a description of these groups, not a test.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from visualizer.ncu import derived  # noqa: E402


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1  # ties share their mean rank
        i = j + 1
    return r


def spearman(xs: list[float], ys: list[float]) -> float:
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (sx * sy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("ncu_csv", type=Path)
    parser.add_argument("--repeat", default="alone", help="substring of the ncu repeat to use")
    args = parser.parse_args()
    result = json.loads(subprocess.run(
        [sys.executable, "-m", "visualizer.compare", str(args.a), str(args.b), "--json"],
        capture_output=True, text=True, check=True).stdout)  # fmt: skip
    groups = {g["key"]: g for g in result["kernels"]}
    stalls: dict[str, list[float]] = {}
    for r in csv.DictReader(args.ncu_csv.open()):
        if args.repeat not in r["repeat"]:
            continue
        row = {k: (float(v) if v not in ("", None) and k not in ("repeat", "cell", "mode",
               "counter_scope", "group", "stream_label", "kernel_name", "bundle") else v)
               for k, v in r.items()}  # fmt: skip
        share = derived(row)["memory_stall_pct"]
        if share is not None:
            stalls.setdefault(r["group"], []).append(share)
    rows = []
    for key, shares in stalls.items():
        g = groups.get(key)
        if not g or not g["a"] or not g["b"]:
            continue
        a, b = g["a"]["ms_per_frame"], g["b"]["ms_per_frame"]
        rows.append((key, a, b, 100 * (b - a) / a, sum(shares) / len(shares), len(shares)))
    rows.sort(key=lambda r: -r[3])
    print(f"{args.a.name} -> {args.b.name}; memory stalls from repeats matching '{args.repeat}'")
    print(f"{'group':34} {'A ms':>8} {'B ms':>8} {'slowdown':>9} {'mem stall %':>11}  repeats")
    for key, a, b, slow, share, n in rows:
        print(f"{key[:34]:34} {a:8.1f} {b:8.1f} {slow:+8.1f}% {share:11.1f}  {n}")
    if len(rows) >= 3:
        rho = spearman([r[3] for r in rows], [r[4] for r in rows])
        print(
            f"\nSpearman rank correlation (slowdown, memory stall share): {rho:+.2f}, "
            f"n = {len(rows)}"
        )


if __name__ == "__main__":
    main()
