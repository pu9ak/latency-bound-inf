"""Ground-truth check of the ADR tool (#17 ADR): footprints against what the programs must touch.

    uv run python visualizer/scripts/adr_ground_truth.py vectoradd <ADR_OUT>
    uv run python visualizer/scripts/adr_ground_truth.py cache-history <ADR_OUT> CONSUMER N...

ADR_OUT is the folder the tool wrote (one pid-<pid>/ inside); CONSUMER and N in MiB. The
expected ranges come from the program's own allocations (allocations.csv, in allocation order)
and its source:

- vectoradd (NVBit's test app, n = 100,000 doubles): one launch reads all of a and b and writes
  all of c, each 800,000 bytes from the allocation's start.
- cache-history (visualizer/scripts/cache_history.cu): allocations A, B (the largest N each),
  the 256 MiB flush buffer and the 8-byte cycles counter, in that order. A flush launch reads
  all 256 MiB; a consumer reads A[0, consumer); a producer reads the first N bytes of A or B,
  N one of the sizes the run asked for (N = 0 launches no producer); the timed consumer also
  writes one 32-byte sector of the cycles counter.

Prints one line per launch and exits 1 on any mismatch, or on records lost or outside windows.
"""

import csv
import json
import sys
from pathlib import Path

SECTOR = 32


def ranges(window: Path) -> dict[int, dict[str, list[tuple[int, int]]]]:
    out: dict[int, dict[str, list[tuple[int, int]]]] = {}
    with (window / "footprint.csv").open() as f:
        for row in csv.DictReader(f):
            kinds = out.setdefault(int(row["launch_id"]), {"read": [], "write": []})
            kinds[row["kind"]].append((int(row["start"]), int(row["end"])))
    return out


def up(n: int) -> int:
    return -(-n // SECTOR) * SECTOR


def main() -> None:
    program, out_dir = sys.argv[1], Path(sys.argv[2])
    (proc,) = list(out_dir.glob("pid-*"))
    window = proc / "window-0"
    meta = json.loads((window / "meta.json").read_text())
    allocs = [r for r in csv.DictReader((proc / "allocations.csv").open()) if r["event"] == "alloc"]
    base = [int(a["ptr"]) for a in allocs]
    got = ranges(window)
    with (window / "launches.csv").open() as f:
        launches = list(csv.DictReader(f))
    bad = 0
    if program == "vectoradd":
        n = 100_000 * 8
        expected = {
            int(launches[0]["launch_id"]): {
                "read": [(base[0], base[0] + up(n)), (base[1], base[1] + up(n))],
                "write": [(base[2], base[2] + up(n))],
            }
        }
    else:
        consumer = int(float(sys.argv[3]) * 2**20)
        sizes = {int(float(x) * 2**20) for x in sys.argv[4:]} - {0}
        a, b, flush, cycles = base[:4]
        flush_bytes = int(allocs[2]["size"])
        expected = {}
        for row in launches:
            lid = int(row["launch_id"])
            reads = got.get(lid, {}).get("read", [])
            writes = got.get(lid, {}).get("write", [])
            # classify the launch by what it should be, from its read range, then compare exactly
            if reads == [(flush, flush + flush_bytes)]:
                expected[lid] = {"read": [(flush, flush + flush_bytes)], "write": []}
            elif writes:
                expected[lid] = {"read": [(a, a + consumer)], "write": [(cycles, cycles + SECTOR)]}
            elif reads and reads[0][0] == a and reads[0][1] - a == consumer:
                expected[lid] = {"read": [(a, a + consumer)], "write": []}
            elif len(reads) == 1 and reads[0][0] in (a, b) and reads[0][1] - reads[0][0] in sizes:
                expected[lid] = {"read": reads, "write": []}  # a producer of an asked size
            else:
                expected[lid] = {"read": [], "write": []}
    for row in launches:
        lid = int(row["launch_id"])
        have = got.get(lid, {"read": [], "write": []})
        want = expected.get(lid, {"read": [], "write": []})
        ok = have == want
        bad += not ok
        state = "ok" if ok else "MISMATCH"
        print(f"launch {lid}: {state} read {have['read']} write {have['write']}"
              + ("" if ok else f" expected {want}"))  # fmt: skip
    lost = meta["records_lost"]
    print(f"records pushed {meta['records_pushed']}, received {meta['records_received']}, "
          f"lost {lost}")  # fmt: skip
    if lost or bad:
        sys.exit(1)
    print(f"{program}: all {len(launches)} launches match")


if __name__ == "__main__":
    main()
