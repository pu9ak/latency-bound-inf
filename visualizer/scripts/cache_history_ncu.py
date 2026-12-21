"""L2 counters of the cache-history microbenchmark under Nsight Compute (#19, #43).

Reads the raw.csv that `visualizer.capture --ncu-program` exports (Nsight Compute's raw page,
kernels renamed by their NVTX range "timed <same|alternate> <bytes>"). For each range it prints
the number of profiled launches, the median of each counter (L2 hit rate, L2 sectors, L2
lookup misses, DRAM read, kernel time; units as exported) and the range of the L2 hit rate,
and which range held the first profiled launch of the process. Nothing is stored.

    uv run python visualizer/scripts/cache_history_ncu.py <profiles/<ts>-ncu-cache-history>
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

COLUMNS = {
    "L2 hit %": "lts__t_sector_hit_rate.pct",
    "L2 sectors": "lts__t_sectors.sum",
    "L2 miss sectors": "lts__t_sectors_lookup_miss.sum",
    "DRAM read": "dram__bytes_read.sum",
    "time (unit above)": "gpu__time_duration.sum",
}


def number(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def main(folder: Path) -> None:
    with (folder / "raw.csv").open(newline="") as f:
        rows = list(csv.reader(f))
    header, units, data = rows[0], rows[1], rows[2:]
    name_col = header.index("Kernel Name")
    cols = {label: header.index(metric) for label, metric in COLUMNS.items() if metric in header}
    missing = [label for label in COLUMNS if label not in cols]
    unit = {label: units[i] for label, i in cols.items()}
    print(f"{folder.name}: {len(data)} profiled launches; units {unit}")
    if missing:
        print(f"  columns not in the export: {missing}")
    groups: dict[str, list[list[str]]] = defaultdict(list)
    for row in data:
        groups[row[name_col].split("/")[0]].append(row)  # "timed same 0/read_kernel(...)"

    def order(name: str) -> tuple:
        parts = name.split()
        return (parts[1] if len(parts) > 2 else name, number(parts[-1]) or 0)

    hit = cols.get("L2 hit %")
    print(f"{'NVTX range':32} {'n':>3} " + " ".join(f"{label[:16]:>16}" for label in cols)
          + f" {'L2 hit % min-max':>18}")  # fmt: skip
    for name in sorted(groups, key=order):
        values = []
        for i in cols.values():
            seen = [v for v in (number(r[i]) for r in groups[name]) if v is not None]
            med = statistics.median(seen) if seen else None
            values.append(f"{med:16.2f}" if med is not None else f"{'-':>16}")
        spread = ""
        if hit is not None:
            seen = [v for v in (number(r[hit]) for r in groups[name]) if v is not None]
            spread = f" {min(seen):8.2f}-{max(seen):<9.2f}" if seen else ""
        print(f"{name[:32]:32} {len(groups[name]):3d} " + " ".join(values) + spread)
    first = min(data, key=lambda r: number(r[header.index("ID")]) or 0)
    print(f"first profiled launch: {first[name_col].split('/')[0]}, L2 hit "
          f"{first[hit] if hit is not None else '-'} %")  # fmt: skip


if __name__ == "__main__":
    main(Path(sys.argv[1]))
