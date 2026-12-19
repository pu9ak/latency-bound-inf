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
from pathlib import Path

# Step 1, clocks pinned (GPU 1386 MHz, memory 4266 MHz), median of 5 repeats.
L2_READ_GBPS, L2_SMS, L2_MHZ = 1418.7, 20, 1386.0  # stream read, 32 MiB (all SMs)
DRAM_READ_GBPS = 256.0  # stream read, 1 GiB
MEMORY_STALLS = ("long_scoreboard", "lg_throttle", "tex_throttle", "drain")
STALL_PREFIX = "smsp__average_warps_issue_stalled_"
STALL_SUFFIX = "_per_issue_active.ratio"
COLUMNS = {
    "time_ns": "gpu__time_duration.sum",
    "clock_hz": "gpc__cycles_elapsed.avg.per_second",
    "sm_count": "launch__sm_count",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "l2_sectors": "lts__t_sectors.sum",
    "l2_miss_sectors": "lts__t_sectors_lookup_miss.sum",
    "grid": "launch__grid_size",
    "block": "launch__block_size",
}
SCALE = {"ns": 1, "us": 1e3, "usecond": 1e3, "ms": 1e6, "msecond": 1e6, "nsecond": 1,
         "hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "cycle/second": 1,
         "cycle/nsecond": 1e9, "cycle/usecond": 1e6}  # fmt: skip


def number(text: str, unit: str = "") -> float | None:
    try:
        value = float(text.replace(",", ""))
    except ValueError:
        return None
    return value * SCALE.get(unit.strip().lower(), 1)


def read_group(path: Path) -> list[dict]:
    rows = list(csv.reader(path.open()))
    if len(rows) < 3:
        return []
    header, units, data = rows[0], rows[1], rows[2:]
    col = {name: i for i, name in enumerate(header)}
    out = []
    for row in data:
        r = {
            k: number(row[col[m]], units[col[m]]) if m in col else None for k, m in COLUMNS.items()
        }
        for name, i in col.items():
            if name.startswith(STALL_PREFIX) and name.endswith(STALL_SUFFIX):
                reason = name.removeprefix(STALL_PREFIX).removesuffix(STALL_SUFFIX)
                r[f"stall_{reason}"] = number(row[i])
        r["kernel_name"] = row[col["Kernel Name"]][:120] if "Kernel Name" in col else ""
        out.append(r)
    return out


def collect(bundles: list[Path]) -> list[dict]:
    rows = []
    for bundle in bundles:
        plan_path = bundle / "ncu" / "plan.json"
        plan = json.loads(plan_path.read_text())["groups"] if plan_path.exists() else []
        labels = {g["group"]: g.get("stream_label", "") for g in plan}
        for repeat_json in sorted((bundle / "ncu").glob("*/repeat.json")):
            meta = json.loads(repeat_json.read_text())
            for target in meta.get("targets", []):
                stem = "".join(c if c.isalnum() or c == "_" else "_" for c in target["group"])
                path = repeat_json.parent / f"{stem}.raw.csv"
                for launch in read_group(path) if path.exists() else []:
                    rows.append({
                        "bundle": bundle.name, "repeat": meta["repeat"], "cell": meta["cell"],
                        "mode": meta["mode"], "counter_scope": meta.get("counter_scope", ""),
                        "group": target["group"], "stream_label": labels.get(target["group"], ""),
                        "launch_skip": target["launch_skip"], **launch,
                    })  # fmt: skip
    return rows


def derived(r: dict) -> dict:
    stalls = {k[6:]: v for k, v in r.items() if k.startswith("stall_") and v is not None}
    total = sum(stalls.values()) or None
    memory = sum(stalls.get(s, 0.0) for s in MEMORY_STALLS)
    l2_bytes = (r["l2_sectors"] or 0) * 32
    if r["l2_miss_sectors"] is not None:
        miss_bytes = r["l2_miss_sectors"] * 32
    else:  # the "warm" metric list has no miss counter: sectors x (1 - hit rate)
        miss_bytes = (r["l2_sectors"] or 0) * 32 * (1 - (r["l2_hit_pct"] or 0) / 100)
    sms, hz = r["sm_count"] or L2_SMS, r["clock_hz"] or L2_MHZ * 1e6
    l2_gbps = L2_READ_GBPS * (sms / L2_SMS) * (hz / 1e6 / L2_MHZ)
    l2_ms, dram_ms = l2_bytes / l2_gbps / 1e6, miss_bytes / DRAM_READ_GBPS / 1e6
    time_ms = (r["time_ns"] or 0) / 1e6
    top = max(stalls, key=stalls.get) if stalls else ""
    return {
        "time_ms": time_ms, "clock_mhz": hz / 1e6, "sms": sms,
        "l2_mb": l2_bytes / 1e6, "miss_mb": miss_bytes / 1e6,
        "expected_ms": max(l2_ms, dram_ms), "bound": "L2" if l2_ms >= dram_ms else "DRAM",
        "memory_stall_pct": 100 * memory / total if total else None, "top_stall": top,
        "dram_gbps": miss_bytes / time_ms / 1e6 if time_ms else None,
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    rows = collect(args.bundles)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith("stall_"), k))
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} launches from {len({r['repeat'] for r in rows})} repeats -> {args.csv}")
    print("expected = max(L2 bytes at L2 read bandwidth, L2-miss bytes at DRAM read bandwidth),"
          " Step 1, scaled to the launch's SMs and clock")  # fmt: skip
    head = (f"{'repeat':38} {'group':34} {'part':8} {'SMs':>3} {'MHz':>5} {'ms':>8} "
            f"{'exp ms':>7} {'by':>4} {'L1 %':>5} {'L2 %':>5} {'L2 MB':>7} {'miss MB':>7} "
            f"{'DRAM GB/s':>9} {'mem stall %':>11}  top stall")  # fmt: skip
    print(head)
    for r in rows:
        d = derived(r)
        part = "encoder" if r["stream_label"] == "vision encoder" else "LM"
        mem = f"{d['memory_stall_pct']:11.1f}" if d["memory_stall_pct"] is not None else f"{'':11}"
        print(f"{r['repeat'][:38]:38} {r['group'][:34]:34} {part:8} {d['sms']:3.0f} "
              f"{d['clock_mhz']:5.0f} {d['time_ms']:8.3f} {d['expected_ms']:7.3f} {d['bound']:>4} "
              f"{r['l1_hit_pct'] or 0:5.1f} {r['l2_hit_pct'] or 0:5.1f} {d['l2_mb']:7.1f} "
              f"{d['miss_mb']:7.1f} {d['dram_gbps'] or 0:9.1f} {mem}  "
              f"{d['top_stall']}")  # fmt: skip


if __name__ == "__main__":
    main()
