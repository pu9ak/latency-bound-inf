"""Sample-weighted DRAM means per capture over chosen frames, from kernel_by_frame.py's CSV.

    uv run python visualizer/scripts/dram_by_frames.py by-frame.csv --frames 2,3,4

The compare view averages every used frame. Use this when some frames must be left out,
for example the first two frames of a SoC capture, where the counters had not yet
registered tenant 0's traffic (soc_dram_timeline.py).
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path)
    parser.add_argument("--frames", default="2,3,4")
    args = parser.parse_args()
    keep = {int(x) for x in args.frames.split(",")}
    pairs = (("gpu_dram_read", "dram_samples"), ("gpu_dram_write", "dram_samples"),
             ("own_read", "own_samples"), ("own_write", "own_samples"))  # fmt: skip
    sums = defaultdict(lambda: defaultdict(float))
    order = []
    with args.csv.open() as f:
        for row in csv.DictReader(f):
            if int(row["frame"]) not in keep:
                continue
            if row["capture"] not in order:
                order.append(row["capture"])
            for value, count in pairs:
                if row[value] and int(row[count]):
                    sums[row["capture"]][value] += float(row[value]) * int(row[count])
                    sums[row["capture"]][value + "_n"] += int(row[count])
    print(f"frames {sorted(keep)}; % of peak, sample-weighted")
    print("capture,gpu_dram_read,gpu_dram_write,dram_samples,own_read,own_write,own_samples")
    for capture in order:
        s, cells = sums[capture], []
        for value, _ in pairs:
            n = s.get(value + "_n", 0)
            cells.append(f"{s[value] / n:.2f}" if n else "")
            if value in ("gpu_dram_write", "own_write"):
                cells.append(str(int(n)))
        print(capture + "," + ",".join(cells))


if __name__ == "__main__":
    main()
