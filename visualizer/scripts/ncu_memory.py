"""#19 E1, E2, E4 from Nsight Compute repeats: hit rates, bytes, memory stalls, expected time.

    uv run python visualizer/scripts/ncu_memory.py --csv OUT.csv <bundle dir> [<bundle dir> ...]

Reads every BUNDLE/ncu/<repeat>/ (repeat.json + one <group>.raw.csv per kernel group, from
`visualizer.capture --ncu-into ... --ncu-plan`). Writes OUT.csv: one row per repeat and kernel
group with the raw ncu values used (no derived columns), and prints the derived tables:

- expected memory time: the group's L2 bytes at the L2 read bandwidth and its L2-miss bytes
  at the DRAM read bandwidth, both from #19 Step 1 (results/2026-12-19-thor-memory-speeds);
  the larger of the two. L2 bandwidth scales with the SMs the kernel ran on and its clock.
- memory stall share: warps stalled on the global memory path (long_scoreboard, lg_throttle,
  tex_throttle, drain) as a share of all warp states per issue cycle (ncu WarpStateStats).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from visualizer.ncu import collect, derived  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--weights", type=Path, help="capture bundle: weight groups by its ms/frame"
    )
    args = parser.parse_args()
    rows = collect(args.bundles)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith("stall_"), k))
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} launches from {len({r['repeat'] for r in rows})} repeats -> {args.csv}")
    print("expected = max(L2 bytes at L2 read bandwidth, L2-miss bytes at DRAM read bandwidth),"
          " Step 1, measured for 6 and 20 SMs, scaled to the clock")  # fmt: skip
    head = (f"{'repeat':38} {'group':34} {'part':8} {'SMs':>3} {'MHz':>5} {'ms':>8} "
            f"{'exp ms':>7} {'by':>4} {'L1 %':>5} {'L2 %':>5} {'L2 MB':>7} {'miss MB':>7} "
            f"{'DRAM GB/s':>9} {'mem stall %':>11}  top stall")  # fmt: skip
    print(head)
    for r in rows:
        d = derived(r)
        part = "encoder" if r["stream_label"] == "vision encoder" else "LM"
        mem = f"{d['memory_stall_pct']:11.1f}" if d["memory_stall_pct"] is not None else f"{'':11}"
        # a warm repeat without the miss counter: the estimate is unusable (visualizer/ncu.py)
        unknown = r["mode"] != "cold" and r["l2_miss_sectors"] is None
        exp = f"{'?':>7} {'?':>4}" if unknown else f"{d['expected_ms']:7.3f} {d['bound']:>4}"
        miss = (
            f"{'?':>7} {'?':>9}" if unknown else f"{d['miss_mb']:7.1f} {d['dram_gbps'] or 0:9.1f}"
        )
        print(f"{r['repeat'][:38]:38} {r['group'][:34]:34} {part:8} {d['sms']:3.0f} "
              f"{d['clock_mhz']:5.0f} {d['time_ms']:8.3f} {exp} "
              f"{r['l1_hit_pct'] or 0:5.1f} {r['l2_hit_pct'] or 0:5.1f} {d['l2_mb']:7.1f} "
              f"{miss} {mem}  {d['top_stall']}")  # fmt: skip
    if args.weights:
        weighted(rows, args.weights)


def capture_ms(bundle_dir: Path) -> dict[str, float]:
    """ms per traced frame of each kernel group in a capture (sum of launch times, mean of the
    frames after the first)."""
    bundle = json.loads((bundle_dir / "bundle.json").read_text())
    k, names = bundle["kernels"], bundle["names"]
    frames = sorted({f for f in k["frame"] if f is not None})[1:]
    total: dict[str, float] = {}
    for i in range(len(k["name"])):
        if k["frame"][i] in frames:
            key = f"{names[k['name'][i]]['short']}|{k['blocks'][i]}|{k['threads'][i]}"
            total[key] = total.get(key, 0.0) + k["dur_us"][i] / 1e3
    return {key: ms / len(frames) for key, ms in total.items()}


def weighted(rows: list[dict], bundle_dir: Path) -> None:
    """Memory stall share per part (encoder, LM), weighted by each group's capture time."""
    ms = capture_ms(bundle_dir)
    print(f"\ntime-weighted memory stall share, weights = ms/frame in {bundle_dir.name}")
    for repeat in sorted({r["repeat"] for r in rows}):
        for part in ("vision encoder", "language model"):
            sel = [r for r in rows if r["repeat"] == repeat and r["stream_label"] == part]
            pairs = [(ms.get(r["group"], 0.0), derived(r)["memory_stall_pct"]) for r in sel]
            pairs = [(w, m) for w, m in pairs if m is not None and w > 0]
            if not pairs:
                continue
            w = sum(x for x, _ in pairs)
            mean = sum(x * m for x, m in pairs) / w
            print(f"  {repeat:38} {part:15} {mean:5.1f}% over {len(pairs)} groups, "
                  f"{w:7.1f} ms/frame")  # fmt: skip


if __name__ == "__main__":
    main()
