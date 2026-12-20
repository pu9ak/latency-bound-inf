"""Were the neighbours busy during tenant 0's frames? (#43 input period with neighbours)

For each harness cell with background tenants (background-<k>.jsonl), and for each tenant-0
frame, the share of its send-to-answer interval that neighbour k had a request in flight
(union of that neighbour's [t_send, t_done] intervals). Both files use the controller's
CLOCK_MONOTONIC. Also prints each neighbour's request count, errors and median request time.
Raw numbers only come from the cell's files; nothing is stored.

    uv run python visualizer/scripts/neighbours_check.py <cell dir> [<cell dir> ...]
"""

import json
import statistics
import sys
from pathlib import Path


def covered(start: float, end: float, spans: list[tuple[float, float]]) -> float:
    """Seconds of [start, end] inside the union of spans (spans sorted by start)."""
    total, cursor = 0.0, start
    for s, e in spans:
        if e <= cursor:
            continue
        if s >= end:
            break
        lo, hi = max(s, cursor), min(e, end)
        if hi > lo:
            total += hi - lo
            cursor = hi
    return total


def check(cell: Path) -> None:
    frames = [json.loads(line) for line in (cell / "records.jsonl").open()]
    answered = [f for f in frames if f.get("t_last_token") is not None]
    print(f"{cell.name}: {len(frames)} tenant-0 frames, {len(answered)} answered")
    for path in sorted(cell.glob("background-*.jsonl")):
        reqs = [json.loads(line) for line in path.open()]
        ok = [r for r in reqs if r.get("error") is None and r.get("t_done") is not None]
        spans = sorted((r["t_send"], r["t_done"]) for r in ok)
        shares = [
            covered(f["t_send"], f["t_last_token"], spans) / (f["t_last_token"] - f["t_send"])
            for f in answered
        ]
        durations = [e - s for s, e in spans]
        print(
            f"  {path.stem}: {len(reqs)} requests, {len(reqs) - len(ok)} errors, "
            f"median request {statistics.median(durations):.2f} s; "
            f"in flight during tenant-0 frames: min {100 * min(shares):.1f}%, "
            f"median {100 * statistics.median(shares):.1f}%"
        )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        check(Path(arg))
