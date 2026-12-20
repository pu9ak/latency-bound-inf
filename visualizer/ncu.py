"""Nsight Compute repeats of a bundle (#19 Step 3): raw values per launch and the derived
memory numbers (expected memory time from #19 Step 1, memory stall share).

A repeat is BUNDLE/ncu/<repeat>/ from `visualizer.capture --ncu-into ... --ncu-plan`:
repeat.json plus one <group>.raw.csv per kernel group (ncu --page raw --csv).

- expected memory time: the launch's L2 bytes at the L2 read bandwidth and its L2-miss bytes
  at the DRAM read bandwidth (Step 1), the larger of the two. The L2 bandwidth is scaled
  measured bandwidth for the launch's SM count: Step 1 on 20 SMs and on a 6-SM MPS partition
  (2026-12-19; linear in between, the nearest measurement outside). L2 bandwidth did not scale
  with SMs: 595 GB/s on 6 SMs against 1,419 on 20 (42% of it with 30% of the SMs), and 6 SMs
  read DRAM at 195 GB/s, not 256. L2 bandwidth is scaled with the launch's clock (Step 1 ran at
  1,386 MHz): an assumption. Miss bytes count reads only (no write-backs).
- memory stall share: warps stalled on the global memory path (long_scoreboard, lg_throttle,
  tex_throttle, drain) as a share of all warp states per issue cycle (WarpStateStats). A stalled
  warp does not mean an idle SM, so this is an upper bound on memory's share of the time.
- L2-miss sectors: the counter when recorded; else sectors x (1 - hit rate) for cold repeats
  (caches flushed), which matched the counter within -3.0% to +4.1% over 20 cold launches on
  2026-12-19. In warm repeats the cache state changes between the replay passes that count hits
  and sectors, and the estimate was off by -217% to +1,507% over 30 warm launches, so a warm
  repeat without the counter has no miss bytes (unknown) and no expected time.
"""

import csv
import json
from pathlib import Path

# Step 1, clocks pinned (GPU 1386 MHz, memory 4266 MHz), median of 5 repeats.
# Step 1 read bandwidth (GB/s) by SM count, clocks pinned at 1,386 MHz GPU / 4,266 MHz memory:
# L2 = stream read 32 MiB, DRAM = stream read 1 GiB (results/2026-12-19-thor-memory-speeds,
# runs 20261219-003127 for 20 SMs and 20261219-064638 for 6 SMs).
READ_GBPS = {6: (594.7, 194.7), 20: (1418.7, 256.0)}  # sms: (l2, dram)
L2_MHZ = 1386.0


def read_bandwidth(sms: float) -> tuple[float, float]:
    """(L2, DRAM) read bandwidth in GB/s for a launch on `sms` SMs, from the measured points."""
    points = sorted(READ_GBPS)
    if sms <= points[0]:
        return READ_GBPS[points[0]]
    if sms >= points[-1]:
        return READ_GBPS[points[-1]]
    lo, hi = max(p for p in points if p <= sms), min(p for p in points if p >= sms)
    if lo == hi:
        return READ_GBPS[lo]
    f = (sms - lo) / (hi - lo)
    return tuple(a + (b - a) * f for a, b in zip(READ_GBPS[lo], READ_GBPS[hi], strict=True))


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
    "regs": "launch__registers_per_thread",
    "smem_static": "launch__shared_mem_per_block_static",
    "smem_dynamic": "launch__shared_mem_per_block_dynamic",
    "spill_ld_sectors": "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "spill_st_sectors": "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "block": "launch__block_size",
}
SCALE = {"ns": 1, "us": 1e3, "usecond": 1e3, "ms": 1e6, "msecond": 1e6, "nsecond": 1,
         "hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "cycle/second": 1,
         "cycle/nsecond": 1e9, "cycle/usecond": 1e6,
         "byte/block": 1, "kbyte/block": 1e3, "mbyte/block": 1e6}  # fmt: skip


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
    l2_bytes = (r["l2_sectors"] or 0) * 32  # 0 when unknown; callers mark it unknown
    if r["l2_miss_sectors"] is not None:
        miss_bytes = r["l2_miss_sectors"] * 32
    else:  # the "warm" metric list has no miss counter: sectors x (1 - hit rate)
        miss_bytes = (r["l2_sectors"] or 0) * 32 * (1 - (r["l2_hit_pct"] or 0) / 100)
    sms, hz = r["sm_count"] or 20, r["clock_hz"] or L2_MHZ * 1e6
    l2_read, dram_read = read_bandwidth(sms)
    l2_gbps = l2_read * (hz / 1e6 / L2_MHZ)
    l2_ms, dram_ms = l2_bytes / l2_gbps / 1e6, miss_bytes / dram_read / 1e6
    time_ms = (r["time_ns"] or 0) / 1e6
    top = max(stalls, key=stalls.get) if stalls else ""
    return {
        "time_ms": time_ms, "clock_mhz": hz / 1e6, "sms": sms,
        "l2_mb": l2_bytes / 1e6, "miss_mb": miss_bytes / 1e6,
        "expected_ms": max(l2_ms, dram_ms), "bound": "L2" if l2_ms >= dram_ms else "DRAM",
        "memory_stall_pct": 100 * memory / total if total else None, "top_stall": top,
        "dram_gbps": miss_bytes / time_ms / 1e6 if time_ms else None,
    }  # fmt: skip


def inconsistent(r: dict) -> str | None:
    """Why a launch's L2 counters cannot be used, or None. ncu collects hits, lookups and
    sectors in different replay passes; under MPS the neighbours' traffic changes between
    passes, and on 2026-12-19 one busy-neighbour launch read 215% hits and negative misses."""
    hit = r.get("l2_hit_pct")
    if hit is not None and not 0 <= hit <= 100:
        return f"L2 hit rate {hit:.1f}% is outside 0-100%: counters from different replay passes"
    if r.get("l2_miss_sectors") is not None and r.get("l2_sectors") is not None:
        if r["l2_miss_sectors"] > r["l2_sectors"] * 1.05:
            return "more L2 misses than L2 sectors: counters from different replay passes"
    return None


def summary(r: dict) -> dict:
    """Raw values and derived numbers of one launch, for the bundle and the viewer."""
    bad = inconsistent(r)
    if bad:
        r = r | {"l2_hit_pct": None, "l2_miss_sectors": None, "l2_sectors": None}
    d = derived(r)
    stalls = {k[6:]: v for k, v in r.items() if k.startswith("stall_") and v is not None}
    total = sum(stalls.values()) or 1.0
    top = sorted(stalls.items(), key=lambda x: -x[1])[:4]
    return {
        "time_ms": round(d["time_ms"], 4), "clock_mhz": round(d["clock_mhz"]), "sms": d["sms"],
        "l1_hit_pct": r["l1_hit_pct"], "l2_hit_pct": r["l2_hit_pct"],
        "regs": r.get("regs"),
        "smem_kb": None if r.get("smem_static") is None
        else round(((r["smem_static"] or 0) + (r.get("smem_dynamic") or 0)) / 1e3, 1),
        "spill_mb": None if r.get("spill_ld_sectors") is None
        else round(((r["spill_ld_sectors"] or 0) + (r.get("spill_st_sectors") or 0)) * 32 / 1e6, 3),
        "l2_mb": round(d["l2_mb"], 2), "miss_mb": round(d["miss_mb"], 2),
        "miss_from_counter": r["l2_miss_sectors"] is not None,
        "expected_ms": round(d["expected_ms"], 4), "bound": d["bound"],
        "memory_stall_pct": (
            None if d["memory_stall_pct"] is None else round(d["memory_stall_pct"], 1)
        ),
        "dram_gbps": None if d["dram_gbps"] is None else round(d["dram_gbps"], 1),
        "stalls_pct": {k: round(100 * v / total, 1) for k, v in top},
        "l2_invalid": bad,
    }  # fmt: skip


def read_repeats(bundle_dir: Path) -> list[dict]:
    """Every Nsight Compute repeat of the bundle: its settings and one summary per kernel group."""
    out = []
    for repeat_json in sorted((bundle_dir / "ncu").glob("*/repeat.json")):
        meta = json.loads(repeat_json.read_text())
        groups = {}
        for target in meta.get("targets", []):
            stem = "".join(c if c.isalnum() or c == "_" else "_" for c in target["group"])
            path = repeat_json.parent / f"{stem}.raw.csv"
            launches = read_group(path) if path.exists() else []
            if launches:
                g = summary(launches[0]) | {"launches": len(launches)}
                if meta["mode"] != "cold" and not g["miss_from_counter"] and not g["l2_invalid"]:
                    why = "warm repeat without the L2-miss counter: the estimate is unusable there"
                    g |= {"miss_mb": None, "expected_ms": None, "bound": None, "dram_gbps": None,
                          "expected_why": why}  # fmt: skip
                if g["l2_invalid"]:
                    g |= {"l2_mb": None, "miss_mb": None, "expected_ms": None, "bound": None,
                          "dram_gbps": None, "expected_why": g["l2_invalid"]}  # fmt: skip
                elif meta.get("counter_scope", "").startswith("device-wide"):
                    # bytes from every MPS client: no expected time for tenant 0's launch
                    why = "L2 bytes are device-wide (every MPS client)"
                    g |= {"expected_ms": None, "bound": None, "bytes_scope": "device-wide",
                          "expected_why": why}  # fmt: skip
                groups[target["group"]] = g
        out.append({
            "repeat": meta["repeat"], "mode": meta["mode"], "cell": meta["cell"],
            "sharing": meta.get("sharing"), "load": meta.get("load"),
            "counter_scope": meta.get("counter_scope", ""), "program": meta.get("program"),
            "clock_control": meta.get("clock_control"), "created": meta.get("created"),
            "source": f"ncu/{meta['repeat']}/<group>.raw.csv", "groups": groups,
        })  # fmt: skip
    return out
