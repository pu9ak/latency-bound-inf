"""Two warp-time replays of the same frame: is warp placement and timing the same? (#43 step 9)

    uv run python visualizer/scripts/warp_compare.py <run A>/pid-<pid> <run B>/pid-<pid>

Each argument is the pid-<pid> folder of a `visualizer.adr --mode warp-time` replay (or of the
tool run directly). Launches are matched by their order among the traced launches of window 0
(the same frame and kernel filter give the same sequence; the script checks the kernel names
and grids match); warps by (block, warp in block). For each launch it prints:

- same SM: the share of warps that ran on the same SM in both replays (block placement);
- start-order agreement: Spearman's rank correlation of the warps' start times, A against B;
- duration: the median and largest |A - B| of a warp's duration, and the correlation of the
  warps' durations, A against B (does the same warp run long in both?).

Warp times include the tool's two hooks (about 5 us per warp on a toy kernel), the same in
both replays. Nothing is stored; the numbers come from the two warps.csv files.
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def load(proc: Path) -> tuple[list[dict], dict[int, list[dict]]]:
    window = proc / "window-0"
    with (window / "launches.csv").open() as f:
        launches = [r for r in csv.DictReader(f) if r["traced"] == "1"]
    warps: dict[int, list[dict]] = defaultdict(list)
    with (window / "warps.csv").open() as f:
        for r in csv.DictReader(f):
            warps[int(r["launch_id"])].append(r)
    return launches, warps


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    for rank, i in enumerate(order):
        out[i] = float(rank)
    return out


def correlation(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3 or statistics.pstdev(a) == 0 or statistics.pstdev(b) == 0:
        return None
    return statistics.correlation(a, b)


def main() -> None:
    la, wa = load(Path(sys.argv[1]))
    lb, wb = load(Path(sys.argv[2]))
    if len(la) != len(lb):
        print(f"traced launches differ: {len(la)} against {len(lb)}; comparing the first "
              f"{min(len(la), len(lb))}")  # fmt: skip
    print(f"{'#':>4} {'kernel':34} {'warps':>6} {'same SM':>8} {'start rank r':>12} "
          f"{'|dDur| med us':>13} {'max us':>8} {'dur r':>6}")  # fmt: skip
    for k, (a, b) in enumerate(zip(la, lb, strict=False)):
        if (a["kernel"], a["grid_x"], a["grid_y"], a["grid_z"]) != (
            b["kernel"], b["grid_x"], b["grid_y"], b["grid_z"]
        ):  # fmt: skip
            print(f"{k:4d} launches differ: {a['kernel'][:40]} against {b['kernel'][:40]}")
            continue
        key = lambda r: (r["ctaid_x"], r["ctaid_y"], r["ctaid_z"], r["warp_in_block"])  # noqa: E731
        A = {key(r): r for r in wa[int(a["launch_id"])]}
        B = {key(r): r for r in wb[int(b["launch_id"])]}
        common = sorted(set(A) & set(B))
        if not common:
            continue
        same_sm = sum(A[c]["smid"] == B[c]["smid"] for c in common) / len(common)
        sa = [float(A[c]["t_start_ns"]) for c in common]
        sb = [float(B[c]["t_start_ns"]) for c in common]
        da = [float(A[c]["t_end_ns"]) - float(A[c]["t_start_ns"]) for c in common]
        db = [float(B[c]["t_end_ns"]) - float(B[c]["t_start_ns"]) for c in common]
        diff = sorted(abs(x - y) / 1e3 for x, y in zip(da, db, strict=True))
        r_start = correlation(ranks(sa), ranks(sb))
        r_dur = correlation(da, db)
        fmt = lambda v: f"{v:6.2f}" if v is not None else "     -"  # noqa: E731
        print(f"{k:4d} {a['kernel'].split('(')[0][:34]:34} {len(common):6d} {100 * same_sm:7.1f}% "
              f"{fmt(r_start):>12} {diff[len(diff) // 2]:13.2f} {diff[-1]:8.2f} "
              f"{fmt(r_dur)}")  # fmt: skip


if __name__ == "__main__":
    main()
