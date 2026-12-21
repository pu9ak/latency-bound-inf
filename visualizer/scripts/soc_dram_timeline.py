"""Whole-chip SoC DRAM throughput in fixed windows from trace start, with frame starts marked.

    uv run python visualizer/scripts/soc_dram_timeline.py <bundle dir> [<bundle dir> ...]

Reads profile.sqlite (SOC_METRICS, raw files on the Thor) and bundle.json (frame starts).
On 2026-12-19 the counters stayed at their idle level for the first two traced frames of
both idle-neighbour captures (until about 45 s after trace start) although the kernels ran;
this prints the windows so the delay can be seen and checked in other captures.
"""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

METRICS = ("DRAM Read Throughput [Throughput %]", "GPU Read Throughput [Throughput %]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--window-s", type=float, default=5.0)
    args = parser.parse_args()
    for bundle_dir in args.bundles:
        db = sqlite3.connect(f"file:{bundle_dir / 'profile.sqlite'}?mode=ro", uri=True)
        names = dict(db.execute("select metricId, metricName from TARGET_INFO_SOC_METRICS"))
        frames = json.loads((bundle_dir / "bundle.json").read_text())["frames"]
        starts = {int(f["t0_ns"] / 1e9 // args.window_s): f["index"] for f in frames}
        print(
            f"== {bundle_dir.name} (window {args.window_s:g} s, mean % of peak; * = frame starts)"
        )
        series = {}
        for metric_id, name in names.items():
            if name not in METRICS:
                continue
            windows = defaultdict(list)
            for t, v in db.execute(
                "select timestamp, value from SOC_METRICS where metricId = ?", (metric_id,)
            ):
                windows[int(t / 1e9 // args.window_s)].append(v)
            series[name] = {w: sum(v) / len(v) for w, v in windows.items()}
        print("t_start_s  frame  " + "  ".join(f"{n.split(' [')[0]:>22}" for n in METRICS))
        for w in sorted(set().union(*[s.keys() for s in series.values()])):
            mark = f"*{starts[w]}" if w in starts else ""
            values = "  ".join(f"{series.get(n, {}).get(w, float('nan')):22.2f}" for n in METRICS)
            print(f"{w * args.window_s:9.0f}  {mark:>5}  {values}")


if __name__ == "__main__":
    main()
